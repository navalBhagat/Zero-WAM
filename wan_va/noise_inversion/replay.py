"""Replay saved validation noise through the frozen unconditioned video sampler."""

from pathlib import Path
from collections import defaultdict
import statistics
import math
import time

import torch

from .artifacts import save_tensors
from .collection import recorded_session
from .dataset import stable_id
from .diagnostics import masked_mse, verify_inputs
from .records import file_sha256, read_json, save_json
from .solver import relative_error

METHODS = ("oracle", "gaussian", "learned", "wrong_demo")


def scaled_noises(tensors, predictions, scales):
    """Keep the seed fixed and vary only the predicted correction amplitude."""
    if (
        not scales
        or len(set(scales)) != len(scales)
        or any(not math.isfinite(a) or a < 0 for a in scales)
    ):
        raise ValueError(
            "Correction scales must be distinct finite nonnegative numbers"
        )
    original = tensors["original"].float()
    correction = predictions["learned"].float() - original
    noises = dict(oracle=tensors["recovered"])
    for scale in scales:
        name = (
            "gaussian"
            if scale == 0
            else "learned" if scale == 1 else f"scale_{scale:g}"
        )
        noises[name] = (
            original
            if scale == 0
            else predictions["learned"] if scale == 1 else original + scale * correction
        )
    return noises


def check_sampler(server, record):
    if not server.job_config.video_state_fp32:
        raise ValueError("Replay requires VIDEO_STATE_FP32=1, as in collection")
    if record["solver_steps"] != server.job_config.num_inference_steps:
        raise ValueError("Replay solver steps differ from collection")
    if record["dtype"] != str(server.dtype):
        raise ValueError("Replay model dtype differs from collection")
    if (
        Path(record["model_path"]).resolve()
        != Path(server.job_config.model_path).resolve()
    ):
        raise ValueError("Replay backbone path differs from collection")


@torch.no_grad()
def replay_pair(server, request):
    if "sensitivity" in request:
        from .sensitivity import replay_sensitivity

        return replay_sensitivity(server, request)
    case = request["replay_case"]
    verify_inputs(case["inputs"])
    if file_sha256(request["prediction"]) != request["prediction_sha256"]:
        raise ValueError("Adapter prediction file changed")
    record, context = case["record"], read_json(case["context"])
    check_sampler(server, record)
    output = Path(request["output"])
    signature = stable_id(
        case,
        request["prediction_sha256"],
        request["oracle_atol"],
        request["oracle_rtol"],
        request["preview"],
    )
    if "scales" in request:
        signature = stable_id(
            signature, request["scales"], request.get("reference_metrics")
        )
    saved = read_json(output / "record.json")
    if saved and saved.get("signature") != signature:
        raise ValueError("Replay output belongs to different inputs")
    if saved and saved.get("status") == "completed":
        return dict(replay=saved)
    tensors = torch.load(record["pair"], map_location="cpu", weights_only=True)
    predictions = torch.load(
        request["prediction"], map_location="cpu", weights_only=True
    )
    noises = dict(
        oracle=tensors["recovered"], gaussian=tensors["original"], **predictions
    )
    required = {"learned", "wrong_demo"}
    allowed = required | {"same_demo"}
    if not required <= set(predictions) or set(predictions) - allowed:
        raise ValueError(
            "Replay requires saved correct-demo and wrong-demo predictions"
        )
    if "scales" in request:
        if request["preview"]:
            raise ValueError(
                "Strength sweep measures latents only; use existing diagnostic previews"
            )
        noises = scaled_noises(tensors, predictions, request["scales"])
    target = tensors["target"].float()
    session = recorded_session(
        server, context, "control", record["seed"], output / "session"
    )
    metrics, videos = {}, {"teacher": target}
    started = time.perf_counter()
    for method in noises:
        session.build_context(False)
        if server.use_icl or server.use_text:
            raise ValueError("Replay backbone must receive no ICL or text")
        server._infer_icl(
            dict(
                initial_latent=session.initial_frame,
                video_noise=noises[method],
                action_noise=tensors["action_noise"],
                video_only=True,
            )
        )
        video = server.last_predicted_latents.detach().float().cpu()
        if not torch.isfinite(video).all():
            raise ValueError(f"Nonfinite replay video: {method}")
        error = relative_error(video, target, context["chunk"] == 0)
        metrics[method] = dict(
            mse=masked_mse(video, target, tensors["mask"]), relative_error=error
        )
        videos[method] = video
        if method == "oracle":
            expected = record["reconstruction_error"]
            tolerance = request["oracle_atol"] + request["oracle_rtol"] * abs(expected)
            if abs(error - expected) > tolerance:
                raise ValueError(
                    f"Oracle replay error {error:.6f} does not match collection {expected:.6f}; "
                    "check backbone weights, sampler, and history before comparing learned noise"
                )
    for method, expected in request.get("reference_metrics", {}).items():
        if method not in ("gaussian", "learned"):
            continue
        tolerance = request["oracle_atol"] + request["oracle_rtol"] * abs(
            expected["mse"]
        )
        if abs(metrics[method]["mse"] - expected["mse"]) > tolerance:
            raise ValueError(
                f"Repeated {method} control differs from source diagnostics"
            )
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
        chunk=case["chunk"],
        seed=record["seed"],
        collection_oracle_error=record["reconstruction_error"],
        metrics=metrics,
        seconds=time.perf_counter() - started,
        preview=request["preview"],
    )
    save_json(output / "record.json", result)
    return dict(replay=result)


def summarize_replays(results):
    tasks = defaultdict(list)
    for result in results:
        tasks[result["task"]].append(result)
    rows = []
    for task, cases in sorted(tasks.items()):
        baseline = statistics.mean(case["metrics"]["gaussian"]["mse"] for case in cases)
        methods = list(METHODS)
        if all("same_demo" in case["metrics"] for case in cases):
            methods.append("same_demo")
        for method in methods:
            mse = statistics.mean(case["metrics"][method]["mse"] for case in cases)
            rows.append(
                dict(
                    task=task,
                    method=method,
                    pairs=len(cases),
                    contexts=len({case["context"] for case in cases}),
                    mse=mse,
                    relative_error=statistics.mean(
                        case["metrics"][method]["relative_error"] for case in cases
                    ),
                    improvement_percent=(
                        100 * (1 - mse / baseline) if baseline else None
                    ),
                    beats_gaussian_fraction=statistics.mean(
                        case["metrics"][method]["mse"]
                        < case["metrics"]["gaussian"]["mse"]
                        for case in cases
                    ),
                )
            )
    macro = (
        {
            method: dict(
                mse=statistics.mean(
                    row["mse"] for row in rows if row["method"] == method
                ),
                relative_error=statistics.mean(
                    row["relative_error"] for row in rows if row["method"] == method
                ),
            )
            for method in sorted({row["method"] for row in rows})
        }
        if rows
        else {}
    )
    return dict(tasks=rows, macro=macro)
