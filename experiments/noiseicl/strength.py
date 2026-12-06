"""Direct validation strength planning and dependency-aware submission."""

import math
from pathlib import Path

from wan_va.noise_inversion.records import read_json


DEFAULT_SCALES = (0.0, 0.25, 0.5, 1.0)


def validate_scales(scales):
    if (not scales or len(set(scales)) != len(scales)
            or any(not math.isfinite(scale) or scale < 0 for scale in scales)):
        raise ValueError("Scales must be distinct finite nonnegative numbers")
    if 0 not in scales or 1 not in scales:
        raise ValueError("Include scales 0 and 1 for Gaussian and full-strength controls")


def plan_validation_strength(directory, training, contexts_per_task=5,
                             seed=7654321, scales=DEFAULT_SCALES, hours=3):
    """Use a completed training campaign's dataset and selected checkpoint."""
    from .diagnostics import plan_diagnostics

    training = Path(training).resolve()
    manifest = read_json(training / "manifest.json")
    jobs = [job for job in manifest["jobs"] if job["kind"] == "train"]
    if len(jobs) != 1:
        raise ValueError("Expected one training job in --training")
    job = jobs[0]
    output = training / "jobs" / job["name"]
    summary = read_json(output / "summary.json", {})
    if summary.get("status") != "completed" or summary.get("selection_split") != "val":
        raise ValueError("Use completed validation-selected training")
    return plan_diagnostics(
        directory, job["dataset"], output / "adapter.pt",
        cluster=manifest["settings"]["cluster"], hours=hours,
        contexts_per_task=contexts_per_task, repeats=1, seed=seed,
        previews_per_task=0, split="val", strength_scales=scales,
    )


def submit_validation_strength(directory, max_concurrent=2):
    """Submit the adapter first, then an afterok GPU array; no polling needed."""
    from .submission import submit

    if max_concurrent < 1:
        raise ValueError("Concurrency limit must be positive")
    manifest = read_json(Path(directory) / "manifest.json")
    adapter = submit(directory, limit=1)
    sweeps = submit(directory, limit=len(manifest["jobs"]), max_concurrent=max_concurrent)
    return dict(adapter=adapter, sweeps=sweeps)
