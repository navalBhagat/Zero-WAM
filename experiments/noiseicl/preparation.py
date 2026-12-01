"""Prepare paired recorded histories for a configurable noise collection campaign."""

import json
from collections import Counter
from pathlib import Path

from wan_va.noise_inversion.dataset import index_contexts, read_lines, split_violations
from wan_va.noise_inversion.records import read_json, save_json
from .config import Settings, UNSEEN_TASKS
from .planning import plan


def prepare_collection(
    trajectories,
    output,
    directory,
    tasks,
    demos_per_task=50,
    points=10,
    seeds=50,
    pairs_per_job=100,
    cluster="das6",
    hours=3,
    seed=1234,
):
    if not tasks or len(set(tasks)) != len(tasks) or set(tasks) & set(UNSEEN_TASKS):
        raise ValueError("Choose distinct seen tasks; held-out tasks are excluded")
    if min(demos_per_task, points, seeds, pairs_per_job) < 1:
        raise ValueError("Demo, history, seed and job counts must be positive")
    settings = Settings(
        stage=4,
        cluster=cluster,
        hours=hours,
        sampling_seed=seed,
        points_per_trajectory=points,
        seeds_per_point=seeds,
        pairs_per_job=pairs_per_job,
    )
    settings.validate()
    source = Path(trajectories).resolve()
    output, directory = Path(output).resolve(), Path(directory).resolve()
    if output.exists() or directory.exists():
        raise FileExistsError("Choose fresh index and campaign directories")
    rows = read_lines(source)
    inventory, selected = {}, []
    missing = []
    for task in tasks:
        candidates = [dict(row) for row in rows if row["task"] == task]
        demos = {}
        for row in candidates:
            for key in ("demo_latent", "initial", "history"):
                row[key] = str((source.parent / Path(row[key]).expanduser()).resolve())
                if not Path(row[key]).exists():
                    raise FileNotFoundError(row[key])
            demos.setdefault(row["demo_latent"], []).append(row)
        inventory[task] = dict(
            available_trajectories=len(candidates), available_demos=len(demos)
        )
        if len(demos) < demos_per_task:
            missing.append(
                f"{task}: requested {demos_per_task} demos, found {len(demos)}"
            )
            continue
        for demo in sorted(demos)[:demos_per_task]:
            # Keep one original pairing per demo. Prefer the longest cached interval;
            # never cross-pair demos or duplicate histories to fill a quota.
            row = min(
                demos[demo],
                key=lambda r: (-int(r["chunk_count"]), str(r["trajectory_id"])),
            )
            selected.append(row)
    if missing:
        raise ValueError(
            "Insufficient released/downloaded demos: " + "; ".join(missing)
        )
    output.mkdir(parents=True)
    manifest = output / "trajectories.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in selected))
    contexts = index_contexts(
        manifest,
        output,
        points=points,
        task_limit=len(tasks),
        trajectories_per_task=demos_per_task,
    )
    errors = split_violations([read_json(context["path"]) for context in contexts])
    if errors:
        raise ValueError("; ".join(errors))
    result = plan(directory, settings, output / "index.json")
    counts = Counter(context["task"] for context in contexts)
    summary = dict(
        tasks={
            task: dict(
                **inventory[task],
                selected_demos=demos_per_task,
                contexts=counts[task],
                pairs=counts[task] * seeds,
                history_shortfall=demos_per_task * points - counts[task],
            )
            for task in tasks
        },
        contexts=len(contexts),
        pairs=len(contexts) * seeds,
        pair_ceiling=len(tasks) * demos_per_task * points * seeds,
        seeds_per_context=seeds,
        points_per_trajectory=points,
        jobs=len(result["jobs"]),
        split_policy="per_task_recording_demo_groups",
        scene_holdout_verified=False,
    )
    save_json(directory / "preparation.json", summary)
    return summary
