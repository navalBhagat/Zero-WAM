"""Recovery preserves completed evidence and rejects changes to model code."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.noiseicl.recovery import repair_rollouts
from experiments.runtime.provenance import snapshot
from experiments.runtime.records import save_json
from experiments.runtime.scenes import (
    ProbeResult, SceneSearch, reuse_completed_scene, select_scene,
)


def test_completed_scene_reuse_preserves_seed_instruction_and_failed_outcome(tmp_path):
    search = SceneSearch(tmp_path / "scenes.json", 10, (10,),
                         receipt=tmp_path / "scene_10_noise_1/control/noise/scene_selection.json")
    select_scene(search, lambda seed: ProbeResult(True, {}))
    reference = tmp_path / "scene_10_noise_1/icl"
    save_json(reference / "config.json", dict(episodes=[dict(
        status="completed", success=False, simulator_seed=10, task_instruction="Do the task",
    )]))
    # No expert callback is involved in reuse, even if a repeated check would fail.
    assert reuse_completed_scene(search, reference) == (10, "Do the task")
    receipt = json.loads(search.receipt.read_text())
    assert receipt["reference_episode"] == str(reference.resolve())
    data = json.loads((reference / "config.json").read_text())
    data["episodes"][0]["simulator_seed"] = 11
    save_json(reference / "config.json", data)
    with pytest.raises(ValueError, match="registered scene"):
        reuse_completed_scene(search, reference)
    data["episodes"][0]["status"] = "incomplete"
    save_json(reference / "config.json", data)
    with pytest.raises(ValueError, match="Episode incomplete"):
        reuse_completed_scene(search, reference)


def make_campaign(root):
    root.mkdir()
    digest = snapshot(root / "source.zip")
    save_json(root / "manifest.json", dict(
        stage="rollouts", source_digest=digest, settings=dict(hours=3),
        jobs=[dict(name="scene", submissions=[dict(job_id="123", status="submitted")])],
    ))
    save_json(root / "jobs/scene/summary.json", dict(status="completed"))


def test_repair_archives_provenance_without_changing_completed_records(tmp_path):
    root = tmp_path / "campaign"
    make_campaign(root)
    record = root / "jobs/scene/summary.json"
    before = record.read_bytes()
    with patch("experiments.noiseicl.recovery.active", return_value=False):
        result = repair_rollouts(root)
    assert result["episode_timeout_seconds"] == 7200
    assert record.read_bytes() == before
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["settings"]["hours"] == 4
    archive = Path(manifest["recoveries"][0]["archive"])
    assert (archive / "source.zip").exists()
    assert (archive / "manifest.json").exists()


def test_repair_rejects_active_jobs_and_unrelated_source_changes(tmp_path):
    from experiments.runtime.provenance import fingerprint

    root = tmp_path / "campaign"
    make_campaign(root)
    with patch("experiments.noiseicl.recovery.active", return_value=True):
        with pytest.raises(ValueError, match="jobs to stop"):
            repair_rollouts(root)
    digest, hashes = fingerprint()
    hashes["wan_va/wan_va_server.py"] = "changed"
    with patch("experiments.noiseicl.recovery.active", return_value=False), patch(
        "experiments.noiseicl.recovery.fingerprint", return_value=(digest, hashes)
    ):
        with pytest.raises(ValueError, match="outside the rollout repair"):
            repair_rollouts(root)
    assert not (root / "recovery").exists()
