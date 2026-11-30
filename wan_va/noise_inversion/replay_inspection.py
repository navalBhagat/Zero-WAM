"""Describe paired replay failures without discarding cases or changing inputs."""

from collections import defaultdict
from pathlib import Path
import statistics

import torch

from .diagnostics import masked_mse, prediction_record, verify_inputs
from .records import read_json


def correction_statistics(case, prediction):
    tensors = torch.load(case["record"]["pair"], map_location="cpu", weights_only=True)
    predicted = torch.load(prediction, map_location="cpu", weights_only=True)["learned"]
    mask = tensors["mask"].bool()
    original, target = tensors["original"].float(), tensors["recovered"].float()
    learned = (predicted.float() - original)[mask]
    oracle = (target - original)[mask]
    learned_norm, oracle_norm = learned.norm().item(), oracle.norm().item()
    cosine = (
        float(torch.dot(learned, oracle) / (learned_norm * oracle_norm))
        if learned_norm and oracle_norm
        else None
    )
    return dict(
        predicted_to_oracle_norm=learned_norm / oracle_norm if oracle_norm else None,
        correction_cosine=cosine,
        noise_mse=masked_mse(predicted, target, tensors["mask"]),
        original_noise_mse=masked_mse(original, target, tensors["mask"]),
    )


def mean_error_summary(rows):
    gaussian = statistics.mean(row["gaussian_mse"] for row in rows)
    learned = statistics.mean(row["learned_mse"] for row in rows)
    positive = [max(0.0, row["excess_mse"]) for row in rows]
    ratios = [row["ratio"] for row in rows if row["ratio"] is not None]
    return dict(
        histories=len(rows),
        gaussian_mse=gaussian,
        learned_mse=learned,
        learned_to_gaussian=learned / gaussian if gaussian else None,
        median_context_ratio=statistics.median(ratios) if ratios else None,
        context_win_fraction=statistics.mean(row["excess_mse"] < 0 for row in rows),
        worst_context_share_of_positive_excess=(
            max(positive) / sum(positive) if sum(positive) else 0.0
        ),
    )


def inspect_replays(directory):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    if not manifest or manifest.get("stage") != "diagnostics":
        raise ValueError("Inspect a completed diagnose campaign")
    spec = manifest["diagnostics"]
    cases = {case["id"]: case for case in spec["cases"]}
    pairs, previews = [], []
    for pair_id in spec["replay_ids"]:
        case = cases[pair_id]
        verify_inputs(case["inputs"])
        result = read_json(directory / "replay" / pair_id / "record.json", {})
        if result.get("status") != "completed":
            raise ValueError(f"Replay is not complete: {pair_id}")
        prediction = prediction_record(
            directory / "jobs/adapter_diagnostics",
            case,
            spec["inputs"][spec["checkpoint"]],
        )
        metrics = result["metrics"]
        gaussian, learned = metrics["gaussian"]["mse"], metrics["learned"]["mse"]
        pairs.append(
            dict(
                id=pair_id,
                task=case["task"],
                context=case["context"],
                chunk=case["chunk"],
                stage="initial" if case["chunk"] == 0 else "later",
                seed=case["record"]["seed"],
                gaussian_mse=gaussian,
                learned_mse=learned,
                oracle_mse=metrics["oracle"]["mse"],
                wrong_demo_mse=metrics["wrong_demo"]["mse"],
                excess_mse=learned - gaussian,
                ratio=learned / gaussian if gaussian else None,
                **correction_statistics(case, prediction["prediction"]),
            )
        )
        preview = directory / "replay" / pair_id / "comparison.mp4"
        if preview.exists():
            previews.append(
                dict(
                    id=pair_id,
                    task=case["task"],
                    chunk=case["chunk"],
                    video=str(preview),
                    image=str(preview.with_suffix(".png")),
                )
            )
    if not pairs:
        raise ValueError("No replay cases to inspect")
    grouped = defaultdict(list)
    for row in pairs:
        grouped[(row["task"], row["context"])].append(row)
    contexts = []
    for (task, context), rows in grouped.items():
        gaussian = statistics.mean(row["gaussian_mse"] for row in rows)
        learned = statistics.mean(row["learned_mse"] for row in rows)
        contexts.append(
            dict(
                task=task,
                context=context,
                chunk=rows[0]["chunk"],
                stage=rows[0]["stage"],
                seeds=len(rows),
                pair_ids=",".join(row["id"] for row in rows),
                gaussian_mse=gaussian,
                learned_mse=learned,
                ratio=learned / gaussian if gaussian else None,
                excess_mse=learned - gaussian,
            )
        )
    tasks, stages = {}, []
    for task in sorted({row["task"] for row in contexts}):
        rows = [row for row in contexts if row["task"] == task]
        tasks[task] = mean_error_summary(rows)
        for stage in ("initial", "later"):
            subset = [row for row in rows if row["stage"] == stage]
            if subset:
                stages.append(
                    dict(task=task, stage=stage, **mean_error_summary(subset))
                )
    return dict(
        tasks=tasks,
        pairs=pairs,
        contexts=contexts,
        stages=stages,
        worst_contexts=sorted(
            contexts, key=lambda row: row["excess_mse"], reverse=True
        )[:10],
        previews=previews,
        note="Seeds are averaged within a history. Histories can share demos; these are descriptive diagnostics, not independent trials. "
        "Positive-excess shares describe concentration of harm and do not exclude cases.",
    )


def summarize_strength(results, scales):
    pairs, grouped = [], defaultdict(list)
    for result in results:
        baseline = result["metrics"]["gaussian"]["mse"]
        for scale in scales:
            method = (
                "gaussian"
                if scale == 0
                else "learned" if scale == 1 else f"scale_{scale:g}"
            )
            row = dict(
                id=result["id"],
                task=result["task"],
                context=result["context"],
                chunk=result["chunk"],
                seed=result["seed"],
                scale=scale,
                mse=result["metrics"][method]["mse"],
                gaussian_mse=baseline,
            )
            pairs.append(row)
            grouped[result["task"], scale].append(row)
    tasks = []
    for (task, scale), rows in sorted(grouped.items()):
        mse = statistics.mean(row["mse"] for row in rows)
        baseline = statistics.mean(row["gaussian_mse"] for row in rows)
        tasks.append(
            dict(
                task=task,
                scale=scale,
                pairs=len(rows),
                contexts=len({row["context"] for row in rows}),
                mse=mse,
                reduction_percent=100 * (1 - mse / baseline) if baseline else None,
                wins=sum(row["mse"] < row["gaussian_mse"] for row in rows),
            )
        )
    macro = (
        {
            str(scale): statistics.mean(
                row["mse"] for row in tasks if row["scale"] == scale
            )
            for scale in scales
        }
        if tasks
        else {}
    )
    return dict(
        tasks=tasks,
        pairs=pairs,
        macro_mse=macro,
        note="Exploratory validation-only scale control, not a held-out test result. All cases remain included.",
    )
