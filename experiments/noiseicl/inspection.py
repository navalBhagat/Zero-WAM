"""Write replay review artifacts and plan fixed-checkpoint strength controls."""

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import math
import tarfile

from experiments.io import write_csv
from experiments.runtime.provenance import snapshot
from wan_va.noise_inversion.diagnostics import prediction_record, verify_inputs
from wan_va.noise_inversion.records import file_sha256, read_json, save_json
from wan_va.noise_inversion.replay_inspection import inspect_replays


def write_inspection(directory, bundle=False):
    directory = Path(directory).resolve()
    result = inspect_replays(directory)
    output = directory / "inspection"
    save_json(
        output / "summary.json",
        {
            key: value
            for key, value in result.items()
            if key not in ("pairs", "contexts")
        },
    )
    for key in ("pairs", "contexts", "stages", "worst_contexts"):
        write_csv(output / f"{key}.csv", result[key])
    lines = [
        "# Replay preview index",
        "",
        "These are the fixed previews selected before replay, not necessarily the worst cases.",
        "",
    ]
    for row in result["previews"]:
        relative = f"../replay/{row['id']}/comparison"
        lines += [
            f"- {row['task']}, chunk {row['chunk']}, `{row['id']}`: "
            f"[video]({relative}.mp4), [image]({relative}.png)"
        ]
    (output / "previews.md").write_text("\n".join(lines) + "\n")
    if bundle:
        # Explicit allowlist: no checkpoints, predictions, or latent tensor files.
        files = [
            path for path in output.iterdir() if path.suffix in (".json", ".csv", ".md")
        ]
        files += list((directory / "replay").glob("*/record.json"))
        files += list((directory / "replay").glob("*/comparison.png"))
        files += list((directory / "replay").glob("*/comparison.mp4"))
        with tarfile.open(output / "replay_review.tar.gz", "w:gz") as archive:
            for path in sorted(files):
                archive.add(path, arcname=str(path.relative_to(directory)))
    return dict(
        tasks=result["tasks"],
        worst_contexts=result["worst_contexts"],
        output=str(output),
        bundle=str(output / "replay_review.tar.gz") if bundle else None,
    )


def plan_strength_sweep(directory, source, scales=(0.0, 0.25, 0.5, 1.0), hours=3):
    directory, source = Path(directory).resolve(), Path(source).resolve()
    original = read_json(source / "manifest.json", {})
    if original.get("stage") != "diagnostics":
        raise ValueError("Strength sweep requires a completed diagnose campaign")
    if original["diagnostics"].get("split", "val") != "val":
        raise ValueError("Strength tuning requires validation diagnostics, never test")
    if directory.exists():
        raise FileExistsError("Choose a fresh sweep directory")
    if hours <= 0 or hours * 60 != round(hours * 60):
        raise ValueError("Choose a positive whole-minute walltime")
    if (
        not scales
        or len(set(scales)) != len(scales)
        or any(not math.isfinite(a) or a < 0 for a in scales)
    ):
        raise ValueError("Scales must be distinct finite nonnegative numbers")
    if 0 not in scales or 1 not in scales:
        raise ValueError(
            "Include scales 0 and 1 to repeat the Gaussian/learned controls"
        )
    spec = deepcopy(original["diagnostics"])
    verify_inputs(spec["inputs"])
    spec.update(
        scales=list(scales),
        preview_ids=[],
        source_diagnostics=str(source),
        prediction_directory=str(source / "jobs/adapter_diagnostics"),
        reference_metrics={},
        reference_inputs={},
    )
    cases = {case["id"]: case for case in spec["cases"]}
    tasks = defaultdict(list)
    for pair_id in spec["replay_ids"]:
        path = source / "replay" / pair_id / "record.json"
        record = read_json(path, {})
        if record.get("status") != "completed":
            raise ValueError(f"Complete source replay before sweeping: {pair_id}")
        prediction_record(
            spec["prediction_directory"],
            cases[pair_id],
            spec["inputs"][spec["checkpoint"]],
        )
        spec["reference_metrics"][pair_id] = record["metrics"]
        spec["reference_inputs"][str(path)] = file_sha256(path)
        tasks[cases[pair_id]["task"]].append(pair_id)
    if not tasks:
        raise ValueError("No source replay cases")
    jobs = [
        dict(name=f"sweep_{task}", kind="replay", task=task, cases=ids, submissions=[])
        for task, ids in sorted(tasks.items())
    ]
    directory.mkdir(parents=True)
    manifest = dict(
        stage="strength_sweep",
        schema_version=1,
        settings=dict(cluster=original["settings"]["cluster"], hours=hours),
        diagnostics=spec,
        source_digest=snapshot(directory / "source.zip"),
        jobs=jobs,
    )
    save_json(directory / "manifest.json", manifest)
    for job in jobs:
        save_json(directory / "jobs" / job["name"] / "settings.json", job)
    return manifest


def strength_report(directory, plots=False):
    from wan_va.noise_inversion.replay_inspection import summarize_strength
    from .reporting import campaign_rows

    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    results = [
        read_json(path) for path in sorted((directory / "replay").glob("*/record.json"))
    ]
    summary = summarize_strength(results, manifest["diagnostics"]["scales"])
    _, _, summary["jobs"] = campaign_rows(directory)
    summary.update(
        planned_pairs=len(manifest["diagnostics"]["replay_ids"]),
        completed_pairs=len(results),
        source_diagnostics=manifest["diagnostics"].get("source_diagnostics"),
        split=manifest["diagnostics"].get("split", "val"),
    )
    write_csv(directory / "strength_tasks.csv", summary["tasks"])
    write_csv(directory / "strength_pairs.csv", summary.pop("pairs"))
    save_json(directory / "analysis.json", summary)
    if plots:
        from experiments.plots.strength import plot_strength

        plot_strength(summary, results, directory)
    return summary
