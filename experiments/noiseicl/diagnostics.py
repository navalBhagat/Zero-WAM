"""Plan diagnostic jobs and write tables; numerical methods live in wan_va."""

from collections import defaultdict
from pathlib import Path

from experiments.io import write_csv
from experiments.runtime.provenance import snapshot
from wan_va.noise_inversion.diagnostics import prepare_cases, replay_sample
from wan_va.noise_inversion.quality import inspect_dataset
from wan_va.noise_inversion.records import read_json, save_json
from .planning import completed_collection


def plan_diagnostics(
    directory,
    dataset,
    checkpoint,
    cluster="das6",
    hours=3,
    contexts_per_task=5,
    repeats=3,
    seed=1234,
    previews_per_task=1,
    split="val",
    strength_scales=None,
    replay_scales=None,
):
    if replay_scales is not None:
        from .strength import validate_scales

        validate_scales(replay_scales)
        if strength_scales is not None:
            raise ValueError("Choose frozen replay scales or validation strength tuning")
    if strength_scales is not None:
        from .strength import validate_scales

        validate_scales(strength_scales)
        if split != "val":
            raise ValueError("Strength tuning requires validation data")
    if (
        cluster not in ("das6", "snellius")
        or hours <= 0
        or hours * 60 != round(hours * 60)
    ):
        raise ValueError(
            "Choose a supported cluster and positive whole-minute walltime"
        )
    if seed < 0 or previews_per_task < 0:
        raise ValueError("Seed and preview count must be nonnegative")
    directory, checkpoint = Path(directory).resolve(), Path(checkpoint).resolve()
    if directory.exists():
        raise FileExistsError("Choose a fresh diagnostic campaign directory")
    dataset = completed_collection(dataset)
    quality = inspect_dataset(dataset, check_tensors=False)
    if not quality["passed"]:
        raise ValueError(
            "Fix dataset quality before diagnostics: "
            + "; ".join(quality["errors"][:5])
        )
    cases, inputs = prepare_cases(dataset, checkpoint, repeats, seed, split)
    replay_ids = replay_sample(cases, contexts_per_task, seed)
    tasks = defaultdict(list)
    for case in cases:
        if case["id"] in replay_ids:
            tasks[case["task"]].append(case)
    previews = []
    for task, chosen in sorted(tasks.items()):
        # One preview per context, not two almost-identical seed previews.
        seen_contexts = set()
        for case in chosen:
            if (
                case["context"] not in seen_contexts
                and len(seen_contexts) < previews_per_task
            ):
                previews.append(case["id"])
                seen_contexts.add(case["context"])
    jobs = [
        dict(name="adapter_diagnostics", kind="adapter_diagnostics", submissions=[])
    ]
    jobs += [
        dict(
            name=f"{'sweep' if strength_scales is not None else 'replay'}_{task}",
            kind="replay",
            task=task,
            cases=[case["id"] for case in chosen],
            depends_on="adapter_diagnostics",
            submissions=[],
        )
        for task, chosen in sorted(tasks.items())
    ]
    directory.mkdir(parents=True)
    spec = dict(
        dataset=str(dataset),
        checkpoint=str(checkpoint),
        cases=cases,
        inputs=inputs,
        split=split,
        noise_source="saved collection noise; seed controls case selection and swaps only",
        repeats=repeats,
        seed=seed,
        replay_ids=replay_ids,
        preview_ids=previews,
        oracle_atol=1e-4,
        oracle_rtol=0.02,
    )
    if strength_scales is not None:
        spec.update(scales=list(strength_scales), reference_metrics={})
    if replay_scales is not None:
        spec.update(scales=list(replay_scales), reference_metrics={})
    manifest = dict(
        schema_version=1,
        stage="strength_sweep" if strength_scales is not None else "diagnostics",
        settings=dict(cluster=cluster, hours=hours),
        source_digest=snapshot(directory / "source.zip"),
        diagnostics=spec,
        jobs=jobs,
    )
    save_json(directory / "manifest.json", manifest)
    for job in jobs:
        save_json(directory / "jobs" / job["name"] / "settings.json", job)
    return manifest


def diagnostic_report(directory, plots=False):
    from wan_va.noise_inversion.replay import summarize_replays

    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    adapter = read_json(directory / "jobs/adapter_diagnostics/results.json", {})
    replays = [
        read_json(path) for path in sorted((directory / "replay").glob("*/record.json"))
    ]
    completed = [row for row in replays if row.get("status") == "completed"]
    jobs = []
    for job in manifest["jobs"]:
        job_root = directory / "jobs" / job["name"]
        saved = read_json(job_root / "summary.json", {})
        timing = read_json(job_root / "diagnostics/job_timing.json", {})
        status = saved.get(
            "status", "incomplete" if timing.get("exit_code", 0) else "pending"
        )
        jobs.append(
            dict(
                job=job["name"],
                status=status,
                gpu_hours=(timing.get("allocated_seconds") or 0) / 3600,
            )
        )
    summary = dict(
        split=manifest["diagnostics"].get("split", "val"),
        jobs=jobs,
        planned_pairs=len(manifest["diagnostics"]["cases"]),
        planned_replay_pairs=len(manifest["diagnostics"]["replay_ids"]),
        completed_replay_pairs=len(completed),
        adapter={key: value for key, value in adapter.items() if key != "rows"},
        replay=summarize_replays(completed),
    )
    # Retain the existing validation-report field for downstream readers.
    if summary["split"] == "val":
        summary["planned_validation_pairs"] = summary["planned_pairs"]
    if adapter:
        write_csv(directory / "noise_pairs.csv", adapter["rows"])
        write_csv(directory / "noise_tasks.csv", adapter["tasks"])
    write_csv(directory / "replay_tasks.csv", summary["replay"]["tasks"])
    save_json(directory / "analysis.json", summary)
    if plots:
        from experiments.plots.evaluation import plot_replay

        plot_replay(summary, directory)
    return summary
