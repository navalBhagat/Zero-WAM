"""Plan additional optimizer steps from a completed training-only campaign."""

import argparse
from dataclasses import fields, replace
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.noiseicl.config import Settings
from experiments.noiseicl.planning import plan
from wan_va.noise_inversion.records import file_sha256, read_json, save_json


def extend_training(directory, output, additional_steps, hours, skip_dataset_audit=False):
    import torch

    directory = Path(directory).resolve()
    output = Path(output).resolve()
    if additional_steps < 1:
        raise ValueError("Additional steps must be positive")
    manifest = read_json(directory / "manifest.json")
    if not manifest or manifest.get("stage") != "train":
        raise ValueError("Extension requires a training-only campaign")
    jobs = [job for job in manifest["jobs"] if job["kind"] == "train"]
    if len(jobs) != 1:
        raise ValueError("Expected exactly one training job")
    job = jobs[0]
    source = directory / "jobs" / job["name"]
    if read_json(source / "summary.json", {}).get("status") != "completed":
        raise ValueError("Finish the source training campaign before extending it")
    required = ("latest.pt", "adapter.pt", "training.jsonl")
    for name in required:
        if not (source / name).is_file():
            raise ValueError(f"Missing training state: {source / name}")
    state = torch.load(source / "latest.pt", map_location="cpu", weights_only=False)
    start = state["step"]
    if start != manifest["settings"]["train_steps"]:
        raise ValueError("Latest checkpoint does not match the completed training budget")
    names = {field.name for field in fields(Settings)}
    settings = Settings(**{
        key: value for key, value in manifest["settings"].items() if key in names
    })
    settings = replace(
        settings, train_steps=start + additional_steps, hours=hours,
        skip_dataset_audit=skip_dataset_audit,
    )
    plan(output, settings, dataset=job["dataset"])
    destination = output / "jobs" / "train"
    for name in required:
        shutil.copy2(source / name, destination / name)
    save_json(output / "continued_from.json", dict(
        campaign=str(directory), checkpoint=str(source / "latest.pt"),
        checkpoint_sha256=file_sha256(destination / "latest.pt"),
        start_step=start, additional_steps=additional_steps,
        total_steps=settings.train_steps,
    ))
    return settings.train_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--additional-steps", type=int, default=5000)
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--skip-dataset-audit", action="store_true")
    args = parser.parse_args()
    total = extend_training(
        args.directory, args.output, args.additional_steps,
        args.hours, args.skip_dataset_audit,
    )
    print(f"Planned continuation to step {total}. No jobs submitted.", flush=True)


if __name__ == "__main__":
    main()
