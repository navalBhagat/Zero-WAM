"""Frozen-adapter evaluation on held-out tasks, with fixed scenes and varied noise."""

import math
from pathlib import Path

from evaluation.robotwin.robotwin_icl_human_videos import ROBOTWIN_ICL_UNSEEN_HUMAN_VIDEOS
from experiments.paths import ROOT
from experiments.runtime.provenance import snapshot
from wan_va.noise_inversion.dataset import load_examples
from wan_va.noise_inversion.records import file_sha256, read_json, save_json
from wan_va.noise_inversion.tasks import UNSEEN_TASKS
from .config import Settings

TASKS = ("place_bread_basket", "place_object_scale", "place_empty_cup",
         "stamp_seal", "move_stapler_pad")
NOISE_SEEDS = (910001, 910002, 910003, 910004, 910005)


def resolve_demo(task, latent_root):
    """Use the first published task reference, matching the original reference map."""
    video = Path(ROBOTWIN_ICL_UNSEEN_HUMAN_VIDEOS[task][0])
    parts = video.parts[video.parts.index("human_data") + 1:]
    if parts[0] == latent_root.name:
        parts = parts[1:]
    candidates = [latent_root.joinpath(*parts).with_suffix(".pth")]
    mirrored = list(video.parts)
    mirrored[mirrored.index("human_data")] = "human_latents"
    candidates.append(Path(*mirrored).with_suffix(".pth"))
    # Deliberately omit the ambiguous generated_video_kling-v3.pth root fallback:
    # that basename is shared by all tasks and could silently select a wrong demo.
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Missing cached demo for {task}; expected {candidates[0]}")


def check_demo(path):
    """Validate the student video latent and teacher cached text on CPU."""
    import torch
    from wan_va.noise_inversion.latents import reshape_latent

    data = torch.load(path, map_location="cpu", weights_only=True)
    latent = reshape_latent(data["latent"], data)
    text = data.get("text_emb")
    if latent.ndim != 5 or latent.shape[1] != 48 or not torch.isfinite(latent).all():
        raise ValueError(f"Invalid video latent: {path}")
    if not torch.is_tensor(text) or text.ndim not in (2, 3) or text.numel() == 0 or not torch.isfinite(text).all():
        raise ValueError(f"Teacher requires finite cached text_emb: {path}")


def plan_unseen(directory, training, latent_root=None, scenes=2, scene_start=500000,
                noise_seeds=NOISE_SEEDS, scale=0.5, hours=4, episode_timeout=7200):
    """Create 50 independent jobs; per-task registries freeze scenes across seeds."""
    if not noise_seeds or len(set(noise_seeds)) != len(noise_seeds) or min(noise_seeds) < 0:
        raise ValueError("Choose distinct nonnegative noise seeds")
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Correction strength must be finite and nonnegative")
    if episode_timeout <= 0 or episode_timeout >= hours * 3600:
        raise ValueError("Episode timeout must be shorter than job walltime")
    directory, training = Path(directory).resolve(), Path(training).resolve()
    if directory.exists():
        raise FileExistsError("Choose a fresh unseen campaign directory")
    original = read_json(training / "manifest.json")
    jobs = [job for job in original["jobs"] if job["kind"] == "train"]
    if len(jobs) != 1:
        raise ValueError("Expected one training job")
    train_job = jobs[0]
    output = training / "jobs" / train_job["name"]
    summary = read_json(output / "summary.json", {})
    if summary.get("status") != "completed" or summary.get("selection_split") != "val":
        raise ValueError("Use a completed validation-selected adapter")
    checkpoint = output / "adapter.pt"
    dataset = Path(train_job["dataset"]).resolve()
    settings = Settings(stage=5, cluster=original["settings"]["cluster"],
                        scene_count=scenes, scene_start=scene_start,
                        sampling_seed=noise_seeds[0], hours=hours)
    settings.validate()
    print("Auditing training-task exclusion and collected noise seeds...", flush=True)
    records = load_examples(dataset)
    if not records:
        raise ValueError("Training collection is empty")
    if any(context["task"] in UNSEEN_TASKS for _, context in records):
        raise ValueError("Unseen tasks appear in training collection")
    collected = {int(record["seed"]) for record, _ in records}
    if collected.intersection(noise_seeds):
        raise ValueError("Requested sampling seeds overlap collected noise seeds")
    known_scenes = {int(context["simulator_seed"]) for _, context in records
                    if context.get("simulator_seed") is not None}
    requested = set(range(scene_start, scene_start + scenes))
    if known_scenes & requested:
        raise ValueError("Requested scenes overlap known recorded simulator seeds")
    inputs = {str(checkpoint): file_sha256(checkpoint),
              str(dataset / "manifest.json"): file_sha256(dataset / "manifest.json"),
              str(training / "manifest.json"): file_sha256(training / "manifest.json")}
    latent_root = Path(latent_root or ROOT / "data/HumanGen/human_latents/robotwin").resolve()
    demos = {}
    for task in TASKS:
        demo = resolve_demo(task, latent_root)
        print(f"Checking {task} demo: {demo}", flush=True)
        check_demo(demo)
        demos[task] = str(demo)
        inputs[str(demo)] = file_sha256(demo)
    jobs = [dict(
        name=f"{task}_{scene}_noise_{seed}", kind="evaluate", task=task,
        scene=scene, sampling_seed=seed, demo_latent=demos[task],
        reserved_scenes=sorted(requested | known_scenes),
        methods=["icl", "control", "oracle", "learned"],
        depends_on=None, submissions=[],
    ) for task in TASKS for scene in sorted(requested) for seed in noise_seeds]
    directory.mkdir(parents=True)
    manifest = dict(
        schema_version=1, stage="rollouts", split="unseen", tasks=list(TASKS),
        deferred_tasks=["open_microwave", "stack_blocks_three"],
        settings=settings.to_dict(), sampling_seeds=list(noise_seeds), fixed_scenes=True,
        adapter=str(checkpoint), dataset=str(dataset), training=str(training),
        correction_scale=scale, episode_timeout_seconds=episode_timeout, demos=demos,
        seed_audit=dict(collected_noise_seed_count=len(collected), noise_seed_overlap=False),
        inputs=inputs, jobs=jobs, source_digest=snapshot(directory / "source.zip"),
        protocol="Two scene slots per held-out task, five noise seeds each; one fixed demo per task. "
                 "Shared accepted scene and instruction across seeds/methods; cached expert feasibility. "
                 "Original HumanGen simulator seeds are unknown. Strength frozen using validation video MSE.",
    )
    save_json(directory / "manifest.json", manifest)
    for job in jobs:
        save_json(directory / "jobs" / job["name"] / "settings.json", job)
    return manifest
