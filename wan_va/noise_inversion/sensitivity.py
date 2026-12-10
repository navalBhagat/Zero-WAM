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
    videos = {}
    for name, noise in (
        ("icl", original),
        ("repeat", original),
        ("plus", original + delta),
        ("minus", original - delta),
    ):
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
            raise ValueError(f"Nonfinite sensitivity video: {name}")
        if context["chunk"] == 0 and not torch.equal(
            video[:, :, :1], session.initial_frame.float()[:, :, :1]
        ):
            raise ValueError("Observed first frame changed")
        videos[name] = video
    if not torch.allclose(videos["icl"], videos["repeat"], atol=1e-6, rtol=1e-5):
        raise ValueError("Repeated ICL baseline is not reproducible")
    metrics = {
        name: video_metrics(videos[name], videos["icl"], mask)
        for name in ("repeat", "plus", "minus")
    }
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
    save_json(output / "record.json", result)
    return dict(replay=result)
