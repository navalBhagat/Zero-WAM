"""Paired ICL replay under magnitude-matched, independent noise perturbations."""

import math
from collections import defaultdict
from pathlib import Path

import torch

from .artifacts import save_tensors
from .collection import recorded_session
from .dataset import stable_id
from .diagnostics import masked_mse, verify_inputs
from .records import read_json, save_json
from .replay import check_sampler


def validate_multipliers(multipliers):
    if (
        not multipliers or len(set(multipliers)) != len(multipliers)
        or any(not math.isfinite(value) or value < 0 for value in multipliers)
        or 0 not in multipliers or 1 not in multipliers
    ):
        raise ValueError("Use distinct finite nonnegative multipliers including 0 and 1")


def calibration_rms(examples, scale=0.5):
    """Average correction energy by seed, history, then task before taking RMS.

    Examples contain task, context, pair path and saved prediction path. No
    adapter is loaded; its predictions are used only to establish a fixed scale.
    """
    histories = defaultdict(list)
    for example in examples:
        pair = torch.load(example["pair"], map_location="cpu", weights_only=True)
        prediction = torch.load(
            example["prediction"], map_location="cpu", weights_only=True
        )
        energy = masked_mse(prediction["learned"], pair["original"], pair["mask"])
        if not math.isfinite(energy):
            raise ValueError("Nonfinite calibration correction")
        histories[(example["task"], example["context"])].append(energy)
    tasks = defaultdict(list)
    for (task, _), energies in histories.items():
        tasks[task].append(sum(energies) / len(energies))
    if not tasks or not math.isfinite(scale) or scale < 0:
        raise ValueError("Require calibration examples and a finite nonnegative scale")
    mean_energy = sum(
        sum(values) / len(values) for values in tasks.values()
    ) / len(tasks)
    return scale * math.sqrt(mean_energy)


def perturbation_like(original, mask, rms, seed):
    """Draw an independent Gaussian direction with exact masked RMS."""
    if not math.isfinite(rms) or rms < 0 or mask.sum() <= 0:
        raise ValueError("Require finite nonnegative RMS and a nonempty mask")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    direction = torch.randn(original.shape, generator=generator, dtype=torch.float32)
    direction *= mask.cpu()
    magnitude = masked_mse(direction, torch.zeros_like(direction), mask.cpu()) ** 0.5
    return direction * (rms / magnitude)


def video_metrics(video, baseline, mask):
    """Measure future latents only; observed frames have no per-frame score."""
    frame_mse = []
    for index in range(mask.shape[2]):
        frame = slice(index, index + 1)
        frame_mask = mask[:, :, frame]
        error = None
        if frame_mask.sum() > 0:
            error = masked_mse(video[:, :, frame], baseline[:, :, frame], frame_mask)
        frame_mse.append(error)
    return dict(mse=masked_mse(video, baseline, mask), frame_mse=frame_mse)


@torch.no_grad()
def replay_sensitivity(server, request):
    """Fully denoise matched branches, rebuilding ICL history before each one."""
    case, settings = request["replay_case"], request["sensitivity"]
    verify_inputs(case["inputs"])
    record, context = case["record"], read_json(case["context"])
    if context["split"] != "val":
        raise ValueError("Sensitivity replay requires validation histories")
    check_sampler(server, record)
    output = Path(request["output"])
    signature = stable_id(case, settings, request["preview"])
    saved = read_json(output / "record.json", {})
    if saved and saved.get("signature") != signature:
        raise ValueError("Sensitivity output belongs to different inputs")
    if saved.get("status") == "completed":
        return dict(replay=saved)
    tensors = torch.load(record["pair"], map_location="cpu", weights_only=True)
    original, mask = tensors["original"].float(), tensors["mask"].float()
    seed = int(stable_id(settings["seed"], case["id"])[:15], 16)
    delta = perturbation_like(original, mask, settings["rms"], seed)
    session = recorded_session(
        server, context, "icl", record["seed"], output / "session"
    )
    def denoise(noise):
        session.build_context(True)
        if not server.use_icl or not server.use_text:
            raise ValueError("Both branches must retain ICL and cached text")
        server._infer_icl(
            dict(
                initial_latent=session.initial_frame,
                video_noise=noise,
                action_noise=tensors["action_noise"],
                video_only=True,
            )
        )
        video = server.last_predicted_latents.detach().float().cpu().clone()
        if not torch.isfinite(video).all():
            raise ValueError("Nonfinite sensitivity video")
        if context["chunk"] == 0 and not torch.equal(
            video[:, :, :1], session.initial_frame.float()[:, :, :1]
        ):
            raise ValueError("Observed first frame changed")
        return video

    multipliers = settings.get("multipliers", [0, 1])
    validate_multipliers(multipliers)
    videos = dict(icl=denoise(original), repeat=denoise(original))
    if not torch.allclose(videos["icl"], videos["repeat"], atol=1e-6, rtol=1e-5):
        raise ValueError("Repeated ICL baseline is not reproducible")
    metrics = dict(repeat=video_metrics(videos["repeat"], videos["icl"], mask))
    sweep = []
    for multiplier in sorted(multipliers):
        for branch, sign in (("plus", 1), ("minus", -1)):
            # Zero uses the repeated baseline. Every nonzero size follows the
            # same direction; only its amplitude changes, never the seed.
            noise = original + sign * multiplier * delta
            video = videos["repeat"] if multiplier == 0 else denoise(noise)
            measured = video_metrics(video, videos["icl"], mask)
            sweep.append(dict(
                multiplier=multiplier,
                delta_rms=multiplier * settings["rms"],
                branch=branch,
                input_mse=masked_mse(noise, original, mask),
                **measured,
            ))
            if multiplier == 1:
                # Retain anchor-size latents/previews without storing every
                # denoised sweep chunk in memory or on disk.
                videos[branch] = video
                metrics[branch] = measured
    save_tensors(output / "videos.pt", **videos)
    if request["preview"]:
        from .replay_preview import write_preview

        write_preview(server, videos, output / "comparison.mp4")
    result = dict(
        status="completed",
        signature=signature,
        id=case["id"],
        task=case["task"],
        context=case["context"],
        chunk=context["chunk"],
        seed=record["seed"],
        perturbation_seed=seed,
        perturbation_rms=settings["rms"],
        input_mse=masked_mse(original + delta, original, mask),
        metrics=metrics,
    )
    if "multipliers" in settings:
        result["sweep"] = sweep
    save_json(output / "record.json", result)
    return dict(replay=result)
