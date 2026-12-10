"""Magnitude calibration, matched ICL branches, and validation-only planning."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from wan_va.noise_inversion.records import file_sha256, read_json, save_json
from wan_va.noise_inversion.sensitivity import calibration_rms, perturbation_like, replay_sensitivity
from test_noise_diagnostics import collection, completed_diagnostics


def test_calibration_matches_half_strength_and_weights_histories(tmp_path):
    examples = []
    for index, (task, context, correction) in enumerate([
        ("a", "one", 2), ("a", "one", 2), ("a", "two", 4), ("b", "three", 6),
    ]):
        pair, prediction = tmp_path / f"pair{index}.pt", tmp_path / f"prediction{index}.pt"
        original = torch.zeros(1, 1, 2, 1, 1)
        mask = torch.ones_like(original)
        mask[:, :, :1] = 0
        learned = original + correction
        learned[:, :, :1] = 1000  # Observed frames do not establish the scale.
        torch.save(dict(original=original, mask=mask), pair)
        torch.save(dict(learned=learned), prediction)
        examples.append(dict(task=task, context=context, pair=pair, prediction=prediction))
    assert calibration_rms(examples) == pytest.approx(0.5 * (23 ** 0.5))


def test_perturbation_has_exact_rms_and_preserves_observed_frame():
    original = torch.zeros(1, 2, 3, 4, 4)
    mask = torch.ones_like(original)
    mask[:, :, :1] = 0
    delta = perturbation_like(original, mask, 0.25, 11)
    assert torch.equal(delta, perturbation_like(original, mask, 0.25, 11))
    assert torch.count_nonzero(delta[:, :, :1]) == 0
    assert ((delta.square() * mask).sum() / mask.sum()).item() == pytest.approx(0.25 ** 2)


@pytest.mark.parametrize("sweep", [False, True])
def test_replay_rebuilds_icl_and_compares_denoised_outputs(tmp_path, monkeypatch, sweep):
    shape = (1, 2, 3, 4, 4)
    original = torch.zeros(shape)
    mask = torch.ones_like(original)
    mask[:, :, :1] = 0
    pair, context = tmp_path / "pair.pt", tmp_path / "context.json"
    torch.save(dict(original=original, mask=mask, action_noise=torch.ones(1)), pair)
    save_json(context, dict(split="val", chunk=0))
    case = dict(id="one", task="task", context=str(context), record=dict(pair=str(pair), seed=1),
                inputs={str(pair): file_sha256(pair), str(context): file_sha256(context)})
    calls = []
    noises = []
    server = SimpleNamespace(use_icl=True, use_text=True)
    session = SimpleNamespace(initial_frame=torch.zeros(1, 2, 1, 4, 4))

    def build_context(use_demo):
        assert use_demo
        calls.append("reset")

    def infer(request):
        assert calls[-1] == "reset"
        calls.append("infer")
        noises.append(request["video_noise"].clone())
        server.last_predicted_latents = 2 * request["video_noise"]

    session.build_context = build_context
    server._infer_icl = infer
    monkeypatch.setattr("wan_va.noise_inversion.sensitivity.check_sampler", lambda *args: None)
    monkeypatch.setattr("wan_va.noise_inversion.sensitivity.recorded_session", lambda *args: session)
    request = dict(replay_case=case, sensitivity=dict(rms=0.1, seed=3),
                   output=str(tmp_path / "out"), preview=False)
    if sweep:
        request["sensitivity"]["multipliers"] = [0, 0.5, 1, 2]
    result = replay_sensitivity(server, request)["replay"]
    count = 8 if sweep else 4
    assert calls == ["reset", "infer"] * count
    assert result["metrics"]["repeat"]["mse"] == 0
    assert result["metrics"]["plus"]["mse"] == pytest.approx(0.04)
    assert result["metrics"]["minus"]["frame_mse"][0] is None
    assert replay_sensitivity(server, request)["replay"] == result
    assert len(calls) == 2 * count
    if sweep:
        assert len(result["sweep"]) == 8
        assert result["sweep"][0]["mse"] == 0
        assert result["sweep"][-1]["mse"] == pytest.approx(0.16)
        assert torch.allclose(noises[4], 2 * noises[2])
        assert torch.allclose(noises[6], 4 * noises[2])
        assert torch.equal(noises[2], -noises[3])


def test_planner_reuses_validation_predictions(completed_diagnostics, tmp_path):
    from experiments.noiseicl.sensitivity import plan_sensitivity, sensitivity_report

    with patch("experiments.noiseicl.sensitivity.snapshot", return_value="digest"):
        manifest = plan_sensitivity(tmp_path / "sensitivity", completed_diagnostics,
                                    contexts_per_task=1, seeds_per_context=1)
    assert manifest["stage"] == "icl_sensitivity"
    assert len(manifest["diagnostics"]["replay_ids"]) == 2
    assert manifest["diagnostics"]["sensitivity"]["rms"] > 0
    assert all(job["kind"] == "replay" for job in manifest["jobs"])
    assert sensitivity_report(tmp_path / "sensitivity")["completed_pairs"] == 0
    path = completed_diagnostics / "manifest.json"
    source = read_json(path)
    source["diagnostics"]["split"] = "test"
    save_json(path, source)
    with pytest.raises(ValueError, match="never test"):
        plan_sensitivity(tmp_path / "bad", completed_diagnostics)


def test_sweep_report_generates_combined_task_plot(completed_diagnostics, tmp_path):
    from experiments.noiseicl.sensitivity import plan_sensitivity, sensitivity_report

    directory = tmp_path / "sweep"
    with patch("experiments.noiseicl.sensitivity.snapshot", return_value="digest"):
        manifest = plan_sensitivity(
            directory, completed_diagnostics, contexts_per_task=1,
            seeds_per_context=1, multipliers=[0, 0.5, 1, 2],
        )
    spec = manifest["diagnostics"]
    cases = {case["id"]: case for case in spec["cases"]}
    for pair_id in spec["replay_ids"]:
        case = cases[pair_id]
        save_json(directory / "replay" / pair_id / "record.json", dict(
            status="completed", task=case["task"], context=case["context"], seed=11,
            sweep=[dict(
                multiplier=value, delta_rms=value * spec["sensitivity"]["rms"],
                branch=branch, input_mse=value ** 2, mse=2 * value ** 2,
            ) for value in (0, 0.5, 1, 2) for branch in ("plus", "minus")],
        ))
    summary = sensitivity_report(directory)
    assert summary["completed_pairs"] == 2
    assert summary["macro"][-1]["video_mse"] == 8
    assert len(summary["tasks"]) == 8
    assert (directory / "sensitivity_sweep.png").is_file()
    assert (directory / "sensitivity_sweep.svg").is_file()
    assert (directory / "sensitivity_histories.csv").is_file()


@pytest.mark.parametrize("values", [[], [0, 0.5], [0, 1, 1], [0, 1, -1], [0, 1, float("nan")]])
def test_sweep_rejects_invalid_multipliers(values):
    from wan_va.noise_inversion.sensitivity import validate_multipliers

    with pytest.raises(ValueError, match="multipliers"):
        validate_multipliers(values)
