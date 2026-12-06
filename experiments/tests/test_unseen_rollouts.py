"""Held-out planning, shared scenes, seed propagation and paired reporting."""

import csv
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from experiments.noiseicl.unseen import TASKS, plan_unseen
from experiments.noiseicl.reporting import report
from experiments.runtime.records import save_json
from experiments.runtime.scenes import (
    ProbeResult, SceneSearch, select_scene, freeze_scene_instruction,
)


@pytest.fixture
def training(tmp_path):
    root = tmp_path / "training"
    dataset = tmp_path / "dataset"
    save_json(dataset / "manifest.json", dict(stage="collect"))
    save_json(root / "manifest.json", dict(settings=dict(cluster="das6"), jobs=[
        dict(name="train", kind="train", dataset=str(dataset)),
    ]))
    save_json(root / "jobs/train/summary.json", dict(status="completed", selection_split="val"))
    (root / "jobs/train/adapter.pt").write_bytes(b"checkpoint")
    latent_root = tmp_path / "human_latents/robotwin"
    mapping = {}
    for task in TASKS:
        video = tmp_path / f"human_data/robotwin/run/samples/{task}/video.mp4"
        mapping[task] = [str(video)]
        latent = latent_root / f"run/samples/{task}/video.pth"
        latent.parent.mkdir(parents=True)
        torch.save(dict(latent=torch.zeros(1, 48, 2, 4, 4), text_emb=torch.zeros(2, 8)), latent)
    rows = [(dict(seed=11), dict(task="adjust_bottle", simulator_seed=5))]
    return root, latent_root, mapping, rows


def test_planner_freezes_five_tasks_two_scenes_five_noise_seeds(training, tmp_path):
    root, latents, mapping, rows = training
    with patch("experiments.noiseicl.unseen.load_examples", return_value=rows), patch(
        "experiments.noiseicl.unseen.ROBOTWIN_ICL_UNSEEN_HUMAN_VIDEOS", mapping
    ), patch("experiments.noiseicl.unseen.snapshot", return_value="source"):
        result = plan_unseen(tmp_path / "campaign", root, latents)
    assert len(result["jobs"]) == 50
    assert result["fixed_scenes"]
    assert result["correction_scale"] == .5
    assert result["deferred_tasks"] == ["open_microwave", "stack_blocks_three"]
    assert not any(job["kind"] == "train" for job in result["jobs"])
    assert len({job["name"] for job in result["jobs"]}) == 50
    for task in TASKS:
        jobs = [job for job in result["jobs"] if job["task"] == task]
        assert len({job["demo_latent"] for job in jobs}) == 1
        assert {job["scene"] for job in jobs} == {500000, 500001}
        assert len({job["sampling_seed"] for job in jobs}) == 5
        assert all(job["methods"] == ["icl", "control", "oracle", "learned"] for job in jobs)
    assert all(5 in job["reserved_scenes"] for job in result["jobs"])


def test_planner_rejects_seed_overlap_missing_caption_and_missing_demo(training, tmp_path):
    root, latents, mapping, rows = training
    with patch("experiments.noiseicl.unseen.load_examples", return_value=rows), patch(
        "experiments.noiseicl.unseen.ROBOTWIN_ICL_UNSEEN_HUMAN_VIDEOS", mapping
    ):
        with pytest.raises(ValueError, match="overlap collected"):
            plan_unseen(tmp_path / "overlap", root, latents, noise_seeds=[11])
        latent = latents / f"run/samples/{TASKS[0]}/video.pth"
        torch.save(dict(latent=torch.zeros(1, 48, 2, 4, 4)), latent)
        with pytest.raises(ValueError, match="text_emb"):
            plan_unseen(tmp_path / "badtext", root, latents)
        latent.unlink()
        with pytest.raises(FileNotFoundError, match="Missing cached demo"):
            plan_unseen(tmp_path / "missing", root, latents)
    assert not (tmp_path / "badtext").exists()
    assert not (tmp_path / "missing").exists()


def test_scene_and_instruction_are_reused_across_noise_seeds(tmp_path):
    registry = tmp_path / "scenes.json"
    first = SceneSearch(registry, 10, (10, 11), reuse_feasibility=True)
    accepted, info = select_scene(first, lambda seed: ProbeResult(seed == 12, {"info": {"object": "cup"}}))
    assert accepted == 12
    assert freeze_scene_instruction(first, "Place the cup") == "Place the cup"
    second = SceneSearch(registry, 10, (10, 11), reuse_feasibility=True)
    with patch("builtins.print"):
        accepted2, info2 = select_scene(second, lambda seed: pytest.fail("Expert must not run again"))
    assert accepted2 == accepted and info2 == info
    assert freeze_scene_instruction(second, "A different generated description") == "Place the cup"
    with pytest.raises(ValueError, match="frozen scene"):
        freeze_scene_instruction(second, "Wrong", required="Wrong")
    other = SceneSearch(registry, 11, (10, 11), reuse_feasibility=True)
    assert select_scene(other, lambda seed: ProbeResult(seed > 11, {"info": {}}))[0] == 13


def test_report_pairs_controls_by_scene_and_noise_seed(tmp_path):
    jobs = []
    for seed in (101, 202):
        name = f"scene_noise_{seed}"
        jobs.append(dict(name=name, kind="evaluate", task="task", scene=10,
                         sampling_seed=seed, methods=["control", "learned"]))
        save_json(tmp_path / "jobs" / name / "summary.json", dict(
            status="completed", scene=12, task_instruction="fixed", methods={
                "control": dict(status="completed", success=seed == 101),
                "learned": dict(status="completed", success=seed == 202),
            },
        ))
    save_json(tmp_path / "manifest.json", dict(jobs=jobs, settings=dict(sampling_seed=101)))
    result = report(tmp_path)
    learned = next(row for row in result["success"] if row["method"] == "learned")
    assert learned["rescues"] == 1 and learned["regressions"] == 1
    assert learned["gain_percent"] == 0
    rows = list(csv.DictReader((tmp_path / "trials.csv").open()))
    assert {row["sampling_seed"] for row in rows} == {"101", "202"}
    assert {row["accepted_scene"] for row in rows} == {"12"}
    assert {row["task_instruction"] for row in rows} == {"fixed"}


def test_fixed_scene_receipts_restore_feasibility_and_instruction(tmp_path):
    registry = tmp_path / "scenes.json"
    first = SceneSearch(registry, 10, (10,), reuse_feasibility=True,
                        receipt=tmp_path / "scene_10_noise_101/icl/noise/scene_selection.json")
    select_scene(first, lambda seed: ProbeResult(True, {"info": {"object": "cup"}}))
    freeze_scene_instruction(first, "Keep this instruction")
    registry.unlink()
    second = SceneSearch(registry, 10, (10,), reuse_feasibility=True,
                         receipt=tmp_path / "scene_10_noise_202/icl/noise/scene_selection.json")
    seed, info = select_scene(second, lambda seed: pytest.fail("Do not recheck restored feasibility"))
    assert seed == 10 and info == {"info": {"object": "cup"}}
    assert freeze_scene_instruction(second, "Another") == "Keep this instruction"


def test_restored_replacement_cannot_be_claimed_by_another_scene_slot(tmp_path):
    registry = tmp_path / "scenes.json"
    first = SceneSearch(registry, 10, (10, 11), reuse_feasibility=True,
                        receipt=tmp_path / "scene_10_noise_101/icl/noise/scene_selection.json")
    assert select_scene(first, lambda seed: ProbeResult(seed > 11, {"info": {}}))[0] == 12
    registry.unlink()
    second = SceneSearch(registry, 11, (10, 11), reuse_feasibility=True)
    assert select_scene(second, lambda seed: ProbeResult(seed > 11, {"info": {}}))[0] == 13
