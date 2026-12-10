"""Validation-only sensitivity campaigns using existing saved predictions."""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import math
import statistics

from experiments.io import write_csv
from experiments.runtime.provenance import snapshot
from wan_va.noise_inversion.diagnostics import (
    prediction_record,
    replay_sample,
    verify_inputs,
)
from wan_va.noise_inversion.records import read_json, save_json
from wan_va.noise_inversion.sensitivity import calibration_rms, validate_multipliers


def calibration_examples(cases, prediction_directory, checkpoint_hash):
    """Verify source artifacts and retain every calibration input hash."""
    examples, inputs = [], {}
    for case in cases:
        if read_json(case["context"])["split"] != "val":
            raise ValueError("Source contains a non-validation context")
        verify_inputs(case["inputs"])
        prediction = prediction_record(prediction_directory, case, checkpoint_hash)
        examples.append(dict(
            task=case["task"],
            context=case["context"],
            pair=case["record"]["pair"],
            prediction=prediction["prediction"],
        ))
        inputs.update(case["inputs"])
        inputs[prediction["prediction"]] = prediction["prediction_sha256"]
    return examples, inputs


def plan_sensitivity(
    directory, source, tasks=None, contexts_per_task=3,
    seeds_per_context=3, seed=7654321, hours=3,
    multipliers=None,
):
    if multipliers is not None:
        validate_multipliers(multipliers)
    directory, source = Path(directory).resolve(), Path(source).resolve()
    original = read_json(source / "manifest.json", {})
    if original.get("stage") not in ("diagnostics", "strength_sweep"):
        raise ValueError("Use an existing validation diagnostics or strength campaign")
    spec = deepcopy(original["diagnostics"])
    if spec.get("split") != "val":
        raise ValueError("Calibration and replay must use validation data, never test")
    if not spec.get("replay_ids"):
        raise ValueError("Source has no saved validation replay cases")
    if directory.exists():
        raise FileExistsError("Choose a fresh sensitivity directory")
    if (
        contexts_per_task < 1 or seeds_per_context < 1 or seed < 0
        or not math.isfinite(hours) or hours <= 0
        or hours * 60 != round(hours * 60)
    ):
        raise ValueError("Require positive counts, nonnegative seed and whole-minute walltime")
    verify_inputs(spec["inputs"])
    prediction_directory = spec.get(
        "prediction_directory", str(source / "jobs/adapter_diagnostics")
    )
    cases = {case["id"]: case for case in spec["cases"]}
    available = [cases[pair_id] for pair_id in spec["replay_ids"]]
    examples, calibration_inputs = calibration_examples(
        available, prediction_directory, spec["inputs"][spec["checkpoint"]]
    )
    rms = calibration_rms(examples)
    known_tasks = {case["task"] for case in available}
    if tasks and (len(set(tasks)) != len(tasks) or set(tasks) - known_tasks):
        raise ValueError(f"Choose distinct available tasks: {sorted(known_tasks)}")
    selected = [case for case in available if not tasks or case["task"] in tasks]
    selected_ids = set(replay_sample(selected, contexts_per_task, seed))
    histories, by_task = defaultdict(list), defaultdict(list)
    for case in selected:
        if case["id"] in selected_ids:
            histories[case["context"]].append(case)
    previews = []
    for context_cases in histories.values():
        chosen = sorted(
            context_cases, key=lambda case: (case["record"]["seed"], case["id"])
        )[:seeds_per_context]
        previews.append(chosen[0]["id"])
        by_task[chosen[0]["task"]].extend(case["id"] for case in chosen)
    jobs = [
        dict(name=f"sensitivity_{task}", kind="replay", task=task,
             cases=ids, submissions=[])
        for task, ids in sorted(by_task.items())
    ]
    if not jobs:
        raise ValueError("No saved validation predictions available")
    spec.pop("scales", None)
    spec.pop("reference_metrics", None)
    spec.update(
        prediction_directory=str(prediction_directory),
        replay_ids=[pair_id for job in jobs for pair_id in job["cases"]],
        preview_ids=previews,
        reference_inputs=calibration_inputs,
        sensitivity=dict(
            rms=rms, seed=seed, correction_scale=0.5,
            formula="0.5 * sqrt(equal-task/history/seed mean correction MSE)",
            calibration_pairs=len(examples), source=str(source),
        ),
    )
    if multipliers is not None:
        spec["sensitivity"]["multipliers"] = sorted(multipliers)
    directory.mkdir(parents=True)
    manifest = dict(
        schema_version=1,
        stage="icl_sensitivity",
        settings=dict(cluster=original["settings"]["cluster"], hours=hours),
        diagnostics=spec,
        jobs=jobs,
        source_digest=snapshot(directory / "source.zip"),
    )
    save_json(directory / "manifest.json", manifest)
    for job in jobs:
        save_json(directory / "jobs" / job["name"] / "settings.json", job)
    return manifest


def sensitivity_report(directory):
    directory = Path(directory)
    spec = read_json(directory / "manifest.json")["diagnostics"]
    if "multipliers" in spec["sensitivity"]:
        return sweep_report(directory, spec)
    rows = []
    histories = defaultdict(list)
    for pair_id in spec["replay_ids"]:
        record = read_json(directory / "replay" / pair_id / "record.json", {})
        if record.get("status") != "completed":
            continue
        for branch in ("plus", "minus"):
            row = dict(
                id=pair_id, task=record["task"], context=record["context"],
                seed=record["seed"], branch=branch,
                input_mse=record["input_mse"],
                video_mse=record["metrics"][branch]["mse"],
            )
            rows.append(row)
            histories[(row["task"], row["context"], branch)].append(row["video_mse"])
    tasks = defaultdict(list)
    for (task, _, branch), values in histories.items():
        tasks[(task, branch)].append(statistics.mean(values))
    task_rows = [
        dict(task=task, branch=branch, histories=len(values),
             video_mse=statistics.mean(values))
        for (task, branch), values in sorted(tasks.items())
    ]
    macro = {
        branch: statistics.mean(
            row["video_mse"] for row in task_rows if row["branch"] == branch
        )
        for branch in ("plus", "minus") if task_rows
    }
    summary = dict(
        split="val", planned_pairs=len(spec["replay_ids"]),
        completed_pairs=len(rows) // 2, calibration=spec["sensitivity"],
        tasks=task_rows, macro_mse=macro,
    )
    write_csv(directory / "sensitivity_pairs.csv", rows)
    write_csv(directory / "sensitivity_tasks.csv", task_rows)
    save_json(directory / "analysis.json", summary)
    return summary


def sweep_report(directory, spec):
    """Average signs/seeds within history, histories within task, then tasks."""
    rows, completed = [], 0
    for pair_id in spec["replay_ids"]:
        record = read_json(directory / "replay" / pair_id / "record.json", {})
        if record.get("status") != "completed":
            continue
        if len(record.get("sweep", [])) != 2 * len(spec["sensitivity"]["multipliers"]):
            raise ValueError(f"Incomplete magnitude sweep in completed case: {pair_id}")
        completed += 1
        for measured in record["sweep"]:
            rows.append(dict(
                id=pair_id, task=record["task"], context=record["context"],
                seed=record["seed"], branch=measured["branch"],
                multiplier=measured["multiplier"], delta_rms=measured["delta_rms"],
                input_mse=measured["input_mse"], video_mse=measured["mse"],
            ))
    history_values = defaultdict(list)
    for row in rows:
        history_values[(row["task"], row["context"], row["multiplier"])].append(row["video_mse"])
    history_rows, task_values = [], defaultdict(list)
    rms = spec["sensitivity"]["rms"]
    for (task, context, multiplier), values in sorted(history_values.items()):
        mse = statistics.mean(values)
        history_rows.append(dict(
            task=task, context=context, multiplier=multiplier,
            delta_rms=rms * multiplier, video_mse=mse,
        ))
        task_values[(task, multiplier)].append(mse)
    task_rows = [dict(
        task=task, multiplier=multiplier, delta_rms=rms * multiplier,
        histories=len(values), video_mse=statistics.mean(values),
    ) for (task, multiplier), values in sorted(task_values.items())]
    macro = []
    for multiplier in spec["sensitivity"]["multipliers"]:
        values = [row["video_mse"] for row in task_rows if row["multiplier"] == multiplier]
        if values:
            macro.append(dict(
                multiplier=multiplier, delta_rms=rms * multiplier,
                tasks=len(values), video_mse=statistics.mean(values),
            ))
    summary = dict(
        split="val", planned_pairs=len(spec["replay_ids"]),
        completed_pairs=completed, calibration=spec["sensitivity"],
        tasks=task_rows, macro=macro,
    )
    write_csv(directory / "sensitivity_pairs.csv", rows)
    write_csv(directory / "sensitivity_histories.csv", history_rows)
    write_csv(directory / "sensitivity_tasks.csv", task_rows)
    write_csv(directory / "sensitivity_curve.csv", macro)
    if task_rows:
        from .sensitivity_plot import plot_sensitivity

        plot_sensitivity(directory, task_rows, macro, completed, len(spec["replay_ids"]))
    save_json(directory / "analysis.json", summary)
    return summary
