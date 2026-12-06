"""Removing oracle retains completed evidence and refuses active jobs."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.noiseicl.methods import drop_oracle
from experiments.noiseicl.reporting import report
from experiments.runtime.provenance import snapshot, fingerprint
from experiments.runtime.records import save_json


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "unseen"
    root.mkdir()
    digest = snapshot(root / "source.zip")
    jobs = [dict(name="smoke", kind="evaluate", task="bread", scene=500000,
                 methods=["icl", "control", "oracle", "learned"],
                 submissions=[dict(job_id="123", status="submitted")]),
            dict(name="next", kind="evaluate", task="bread", scene=500001,
                 methods=["icl", "control", "oracle", "learned"], submissions=[])]
    save_json(root / "manifest.json", dict(stage="rollouts", split="unseen",
              source_digest=digest, settings=dict(sampling_seed=910001), jobs=jobs))
    save_json(root / "jobs/smoke/summary.json", dict(status="completed", methods={
        method: dict(status="completed", success=method in ("control", "learned"))
        for method in jobs[0]["methods"]
    }))
    return root


def test_amendment_preserves_results_and_report_uses_three_methods(campaign):
    record = campaign / "jobs/smoke/summary.json"
    before = record.read_bytes()
    with patch("experiments.noiseicl.methods.active", return_value=False):
        result = drop_oracle(campaign)
    assert record.read_bytes() == before
    assert result["planned_primary_episodes"] == 6
    archive = Path(result["archive"])
    original = json.loads((archive / "manifest.json").read_text())
    assert "oracle" in original["jobs"][0]["methods"]
    assert (archive / "source.zip").is_file()
    updated = json.loads((campaign / "manifest.json").read_text())
    assert all(job["methods"] == ["icl", "control", "learned"] for job in updated["jobs"])
    assert updated["jobs"][0]["submissions"] == original["jobs"][0]["submissions"]
    rows = report(campaign)["success"]
    assert {row["method"] for row in rows} == {"icl", "control", "learned"}
    assert all(row["valid"] == 1 for row in rows)


def test_amendment_refuses_active_or_unrelated_changes(campaign):
    with patch("experiments.noiseicl.methods.active", return_value=True):
        with pytest.raises(ValueError, match="queued/running"):
            drop_oracle(campaign)
    digest, hashes = fingerprint()
    hashes["wan_va/wan_va_server.py"] = "different"
    with patch("experiments.noiseicl.methods.active", return_value=False), patch(
        "experiments.noiseicl.methods.fingerprint", return_value=(digest, hashes)
    ):
        with pytest.raises(ValueError, match="Unrelated source"):
            drop_oracle(campaign)
    assert not (campaign / "amendments").exists()
