"""Verify comparisons use measured controls and require matching held-out counts."""

import json

import pytest

from experiments.noiseicl.training_comparison import compare_training
from wan_va.noise_inversion.records import save_json


def test_comparison_outputs_and_mismatched_controls(tmp_path):
    campaigns = [tmp_path / name for name in ("44m", "200m")]
    for campaign, mse in zip(campaigns, (0.17, 0.16)):
        metrics = dict(mse=mse, zero_residual_mse=0.39, count=10)
        save_json(campaign / "jobs/train/summary.json", dict(
            status="completed", selection_split="val", selected_metrics=metrics, test=metrics,
        ))
        history = [dict(step=100, selection_split="val", selection=metrics)]
        (campaign / "jobs/train/training.jsonl").write_text(
            "\n".join(json.dumps(row) for row in history) + "\n"
        )
    output = tmp_path / "plots"
    result = compare_training(campaigns, output)
    gaussian = [row for row in result["metrics"] if row["model"] == "Gaussian"]
    assert all(row["mse"] == 0.39 for row in gaussian)
    assert (output / "validation_mse.png").stat().st_size > 1000
    assert (output / "test_mse.png").stat().st_size > 1000
    path = campaigns[1] / "jobs/train/summary.json"
    summary = json.loads(path.read_text())
    summary["test"]["count"] = 9
    save_json(path, summary)
    with pytest.raises(ValueError, match="controls differ"):
        compare_training(campaigns, tmp_path / "invalid")
