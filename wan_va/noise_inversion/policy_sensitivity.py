"""ICL video-noise perturbations and matched action diagnostics; no inversion."""

import math
import hashlib
from pathlib import Path
import time

import torch

from .artifacts import save_tensors
from .dataset import stable_id
from .records import read_json, save_json


def noise_digest(tensor):
    value = tensor.detach().cpu().contiguous()
    header = f"{value.dtype}:{tuple(value.shape)}:".encode()
    return hashlib.sha256(header + value.view(torch.uint8).numpy().tobytes()).hexdigest()


def validate_perturbation(settings):
    if not settings:
        return None
    result = dict(settings)
    if (result.get("sign") not in (-1, 0, 1)
            or not math.isfinite(float(result["rms"])) or float(result["rms"]) <= 0
            or int(result["seed"]) < 0 or not result.get("key")):
        raise ValueError("Invalid policy perturbation settings")
    return result


def perturb_video(original, settings, chunk):
    """Use a separate CPU generator; never advance the video/action noise stream."""
    from .sensitivity import perturbation_like

    settings = validate_perturbation(settings)
    if settings is None:
        return original, None
    seed = int(stable_id(settings["seed"], settings["key"], chunk)[:15], 16)
    mask = torch.ones_like(original)
    if chunk == 0:
        mask[:, :, :1] = 0
    delta = perturbation_like(original, mask, float(settings["rms"]), seed).to(original)
    video = original + settings["sign"] * delta
    energy = ((video-original).square() * mask).sum() / mask.sum()
    return video, dict(**settings, chunk_seed=seed, input_mse=float(energy))


def action_metrics(prediction, baseline, action_mask, chunk):
    """Normalized active-channel error; omit first-frame actions that are not executed."""
    if prediction.shape != baseline.shape or prediction.ndim != 5:
        raise ValueError("Expected matching [B,C,F,N,1] actions")
    mask = torch.as_tensor(action_mask, device=baseline.device).bool()
    if mask.numel() != baseline.shape[1] or not mask.any():
        raise ValueError("Invalid active action channels")
    start = 1 if chunk == 0 else 0
    difference = (prediction[:, mask, start:].float()-baseline[:, mask, start:].float())
    if not difference.numel() or not torch.isfinite(difference).all():
        raise ValueError("Empty or nonfinite action comparison")
    return dict(normalized_action_mse=float(difference.square().mean()),
                normalized_action_mae=float(difference.abs().mean()),
                normalized_action_max_abs=float(difference.abs().max()))


@torch.no_grad()
def replay_action_sensitivity(server, request):
    from .collection import recorded_session
    from .diagnostics import verify_inputs, masked_mse
    from .replay import check_sampler
    from .sensitivity import perturbation_like

    case = request["action_sensitivity_case"]
    settings = request["policy_sensitivity"]
    output = Path(request["output"])
    signature = stable_id(case, settings)
    saved = read_json(output / "record.json", {})
    if saved.get("signature") not in (None, signature):
        raise ValueError("Action output belongs to different inputs")
    if saved.get("status") == "completed":
        return dict(action_sensitivity=saved)
    verify_inputs(case["inputs"])
    context = read_json(case["context"])
    if context["split"] != "val":
        raise ValueError("Action sensitivity requires validation histories")
    check_sampler(server, case["record"])
    tensors = torch.load(case["record"]["pair"], map_location="cpu", weights_only=True)
    original, mask = tensors["original"].float(), tensors["mask"].float()
    # Exact same perturbation direction as the original video-sensitivity sweep.
    seed = int(stable_id(settings["seed"], case["id"])[:15], 16)
    delta = perturbation_like(original, mask, settings["rms"], seed)
    session = recorded_session(server, context, "icl", case["record"]["seed"], output / "session")
    actions, videos = {}, {}
    started = time.perf_counter()
    branches = [("icl", 0), ("plus", 1), ("minus", -1)]
    if request.get("repeat_baseline"):
        branches.insert(1, ("repeat", 0))
    for branch, sign in branches:
        session.build_context(True)
        if not server.use_icl or not server.use_text:
            raise ValueError("Action branches must retain ICL and cached captions")
        server._infer_icl(dict(initial_latent=session.initial_frame,
                              video_noise=original + sign * delta,
                              action_noise=tensors["action_noise"], video_only=False))
        actions[branch] = server.last_predicted_actions.detach().float().cpu().clone()
        videos[branch] = server.last_predicted_latents.detach().float().cpu().clone()
        if not torch.isfinite(actions[branch]).all() or not torch.isfinite(videos[branch]).all():
            raise ValueError("Nonfinite action/video sensitivity output")
        if context["chunk"] == 0 and not torch.equal(videos[branch][:, :, :1], session.initial_frame.float()[:, :, :1]):
            raise ValueError("Observed frame changed")
    if "repeat" in actions and (not torch.allclose(actions["icl"], actions["repeat"], atol=1e-6, rtol=1e-5)
                                or not torch.allclose(videos["icl"], videos["repeat"], atol=1e-6, rtol=1e-5)):
        raise ValueError("Identical baseline repeat changed")
    metrics = {}
    active = server.action_mask.cpu()
    for branch in actions:
        metrics[branch] = action_metrics(actions[branch], actions["icl"], active, context["chunk"])
        metrics[branch]["video_mse"] = masked_mse(videos[branch], videos["icl"], mask)
        # RoboTwin normalized gripper midpoint is zero (denormalized 0.5).
        grippers = [i for i in (28, 29) if i < active.numel() and active[i]]
        start = 1 if context["chunk"] == 0 else 0
        metrics[branch]["gripper_midpoint_disagreement"] = (
            float(((actions[branch][:, grippers, start:] > 0) !=
                   (actions["icl"][:, grippers, start:] > 0)).float().mean()) if grippers else None)
    save_tensors(output / "actions.pt", **actions)
    result = dict(status="completed", signature=signature, id=case["id"], task=case["task"],
                  context=case["context"], chunk=context["chunk"], seed=case["record"]["seed"],
                  perturbation_seed=seed, perturbation_rms=settings["rms"], metrics=metrics,
                  inversion_used=False, seconds=time.perf_counter()-started)
    save_json(output / "record.json", result)
    return dict(action_sensitivity=result)
