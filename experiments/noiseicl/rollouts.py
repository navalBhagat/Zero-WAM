"""Plan a matched live pilot using a fixed adapter and held-out human demos."""

import math
from pathlib import Path

from experiments.runtime.provenance import snapshot
from wan_va.noise_inversion.dataset import load_examples
from wan_va.noise_inversion.diagnostics import verify_inputs
from wan_va.noise_inversion.records import file_sha256, save_json
from .config import Settings


def plan_rollouts(
    directory,
    dataset,
    checkpoint,
    cluster="das6",
    scenes=5,
    scene_start=200000,
    seed=1234,
    scale=0.25,
    hours=3,
    split="val",
):
    if split not in ("val", "test"):
        raise ValueError("Rollout split must be val or test")
    settings = Settings(
        stage=5,
        cluster=cluster,
        scene_count=scenes,
        scene_start=scene_start,
        sampling_seed=seed,
        hours=hours,
    )
    settings.validate()
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Correction scale must be finite and nonnegative")
    directory = Path(directory).resolve()
    dataset = Path(dataset).resolve()
    checkpoint = Path(checkpoint).resolve()
    if directory.exists():
        raise FileExistsError("Choose a fresh rollout directory")
    demos, known_scenes = {}, {}
    tasks = set()
    collected_noise_seeds = set()
    for record, context in load_examples(dataset):
        collected_noise_seeds.add(int(record["seed"]))
        task = context["task"]
        tasks.add(task)
        if context.get("simulator_seed") is not None:
            known_scenes.setdefault(task, set()).add(int(context["simulator_seed"]))
        if context["split"] == split:
            demos.setdefault(task, set()).add(
                str(Path(context["demo_latent"]).resolve())
            )
    if seed in collected_noise_seeds:
        raise ValueError("Requested sampling seed overlaps collected noise seeds")
    if not tasks or tasks != set(demos):
        raise ValueError("Every seen task needs a human demo in the selected split")
    scenes_requested = range(scene_start, scene_start + scenes)
    if any(set(scenes_requested) & values for values in known_scenes.values()):
        raise ValueError("Requested rollout seeds overlap known dataset scenes")
    inputs = {
        str(checkpoint): file_sha256(checkpoint),
        str(dataset / "manifest.json"): file_sha256(dataset / "manifest.json"),
    }
    jobs = []
    for task in sorted(tasks):
        pool = sorted(demos[task])
        for index, scene in enumerate(scenes_requested):
            demo = pool[index % len(pool)]
            inputs[demo] = file_sha256(demo)
            jobs.append(
                dict(
                    name=f"{task}_{scene}",
                    kind="evaluate",
                    task=task,
                    scene=scene,
                    demo_latent=demo,
                    reserved_scenes=sorted(
                        set(scenes_requested) | known_scenes.get(task, set())
                    ),
                    methods=["icl", "control", "oracle", "learned"],
                    depends_on=None,
                    submissions=[],
                )
            )
    verify_inputs(inputs)
    directory.mkdir(parents=True)
    manifest = dict(
        schema_version=1,
        stage="rollouts",
        settings=settings.to_dict(),
        split=split,
        seed_audit=dict(
            sampling_seed=seed,
            collected_noise_seed_count=len(collected_noise_seeds),
            noise_seed_overlap=False,
        ),
        adapter=str(checkpoint),
        correction_scale=scale,
        inputs=inputs,
        dataset=str(dataset),
        jobs=jobs,
        protocol="Development pilot on fresh requested simulator seeds; dataset scene separation is not verified when original seeds are unavailable.",
        source_digest=snapshot(directory / "source.zip"),
    )
    save_json(directory / "manifest.json", manifest)
    for job in jobs:
        save_json(directory / "jobs" / job["name"] / "settings.json", job)
    return manifest
