"""Plan learned-only episodes with explicitly reused matched control results."""

from copy import deepcopy
from pathlib import Path
import shutil

from experiments.runtime.provenance import snapshot
from experiments.runtime.records import read_episode
from wan_va.noise_inversion.diagnostics import verify_inputs
from wan_va.noise_inversion.records import file_sha256, read_json, save_json
from .config import Settings

CONTROLS = ("icl", "control", "oracle")
SAMPLER_FIELDS = (
    "model_path", "transformer_dtype", "video_state_dtype",
    "video_inference_steps", "action_inference_steps", "frame_chunk_size",
    "sampling_seed",
)


def plan_learned_rerun(directory, source, checkpoint, scale=0.5, hours=3):
    """Copy small control receipts, never control videos/tensors or learned output."""
    import math

    directory, source, checkpoint = (
        Path(path).resolve() for path in (directory, source, checkpoint)
    )
    if directory.exists():
        raise FileExistsError("Choose a fresh learned-rerun directory")
    original = read_json(source / "manifest.json")
    if not original or original.get("stage") != "rollouts":
        raise ValueError("Control source must be a standalone rollout campaign")
    settings = dict(original["settings"], hours=hours)
    # Historical settings may contain planning-only fields no longer in Settings.
    from dataclasses import fields
    Settings(**{key: value for key, value in settings.items()
                if key in {field.name for field in fields(Settings)}}).validate()
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Correction strength must be finite and nonnegative")
    verify_inputs(original.get("inputs", {}))
    inputs = {str(checkpoint): file_sha256(checkpoint)}

    def pin(path):
        path = Path(path).resolve()
        inputs[str(path)] = file_sha256(path)
        return path

    pin(source / "manifest.json")
    copies, jobs = {}, []
    for old in original["jobs"]:
        if old["kind"] != "evaluate":
            raise ValueError("Control source must contain only rollout jobs")
        summary = pin(source / "jobs" / old["name"] / "summary.json")
        if read_json(summary).get("status") != "completed":
            raise ValueError("Finish source rollout jobs before reusing controls")
        seed = old.get("sampling_seed", settings["sampling_seed"])
        trial = Path("trials") / old["task"] / f"scene_{old['scene']}_noise_{seed}"
        episodes, reused = {}, {}
        for method in CONTROLS:
            if method not in old["methods"]:
                raise ValueError(f"Source lacks control method: {method}")
            episode_root = source / trial / method
            episode = read_episode(episode_root)
            if episode["server"].get("noise_method") != method:
                raise ValueError("Source control method differs from episode metadata")
            if episode["server"].get("sampling_seed") != seed:
                raise ValueError("Source episode sampling seed differs from campaign")
            episodes[method] = episode
            reused[method] = str(episode_root)
            for name in ("config.json", "noise/chunks.jsonl"):
                copies[trial / method / name] = pin(episode_root / name)
            receipt = episode_root / "noise/scene_selection.json"
            if receipt.exists():
                copies[trial / method / "noise/scene_selection.json"] = pin(receipt)
        identity = {(ep["simulator_seed"], ep["task_instruction"])
                    for ep in episodes.values()}
        if len(identity) != 1:
            raise ValueError("Source controls do not share scene and instruction")
        baseline = episodes["control"]["server"]
        if any(field not in baseline for field in SAMPLER_FIELDS):
            raise ValueError("Source lacks sampler metadata required for matched reuse")
        if any(any(ep["server"].get(field) != baseline[field]
                   for field in SAMPLER_FIELDS) for ep in episodes.values()):
            raise ValueError("Source controls use different sampling settings")
        registry = Path("trials") / old["task"] / "scenes.json"
        copies[registry] = pin(source / registry)
        if old.get("demo_latent"):
            pin(old["demo_latent"])
        job = deepcopy(old)
        job.update(methods=[*CONTROLS, "learned"], run_methods=["learned"],
                   reused_controls=reused, reference_sampler={
                       field: baseline[field] for field in SAMPLER_FIELDS
                   }, submissions=[], depends_on=None)
        jobs.append(job)
    if not jobs:
        raise ValueError("Source contains no rollout jobs")
    if original.get("dataset"):
        pin(Path(original["dataset"]) / "manifest.json")
    directory.mkdir(parents=True)
    for relative, path in copies.items():
        destination = directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        # The registry is updated by scene reuse; control episode receipts stay fixed.
        if relative.name != "scenes.json":
            pin(destination)
    manifest = dict(
        schema_version=1, stage="rollouts", settings=settings,
        split=original.get("split"), dataset=original.get("dataset"),
        adapter=str(checkpoint), correction_scale=scale, inputs=inputs, jobs=jobs,
        source_digest=snapshot(directory / "source.zip"),
        reused_controls_from=str(source),
        reused_controls_source_digest=original["source_digest"],
        protocol="Only learned episodes are newly executed. Controls are copied historical "
                 "results; scenes, demos, instructions and sampler metadata are matched. "
                 "Simulator physics is not guaranteed bitwise deterministic.",
    )
    for key in ("fixed_scenes", "episode_timeout_seconds", "seed_audit"):
        if key in original:
            manifest[key] = original[key]
    save_json(directory / "manifest.json", manifest)
    for job in jobs:
        save_json(directory / "jobs" / job["name"] / "settings.json", job)
    return manifest
