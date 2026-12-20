"""Matched validation cases, demo swaps, replay gating, and restart behavior."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import pytest
import torch

from experiments.noiseicl.diagnostics import plan_diagnostics
from wan_va.noise_inversion.diagnostics import (
    prepare_cases,
    replay_sample,
    run_adapter_diagnostics,
)
from wan_va.noise_inversion.records import file_sha256, read_json, save_json
from wan_va.noise_inversion.replay import replay_pair, summarize_replays


@pytest.fixture
def collection(tmp_path):
    root = tmp_path / "collection"
    pairs = []
    for task_index, task in enumerate(("adjust_bottle", "beat_block_hammer")):
        for demo_index, split in enumerate(("train", "val", "val", "test")):
            demo = tmp_path / task / f"{split}_{demo_index}.pt"
            demo.parent.mkdir(exist_ok=True)
            value = float(10 * task_index + demo_index + 1)
            torch.save(dict(latent=torch.full((1, 48, 2, 4, 4), value)), demo)
            initial = demo.with_name(f"initial_{demo_index}.pt")
            torch.save(dict(initial_frame=torch.zeros(1, 48, 1, 4, 4)), initial)
            history = demo.with_name(f"history_{demo_index}.pt")
            torch.save(
                dict(
                    video=torch.zeros(1, 48, 2, 4, 4),
                    actions=torch.zeros(1, 30, 2, 16, 1),
                ),
                history,
            )
            for chunk in (0, 1):
                context = root / "contexts" / f"{task}_{demo_index}_{chunk}.json"
                save_json(
                    context,
                    dict(
                        task=task,
                        split=split,
                        demo_id=str(demo_index),
                        demo_latent=str(demo),
                        initial=str(initial),
                        history=[str(history)] if chunk else [],
                        chunk=chunk,
                        trajectory_id=str(demo_index),
                        scene_id=str(demo_index),
                        simulator_seed=None,
                    ),
                )
                for seed in (11, 22):
                    pair_id = f"{task}_{demo_index}_{chunk}_{seed}"
                    path = root / "pairs" / pair_id / "pair.pt"
                    path.parent.mkdir(parents=True)
                    original = torch.zeros(1, 48, 2, 4, 4)
                    mask = torch.ones_like(original)
                    if chunk == 0:
                        mask[:, :, :1] = 0
                    torch.save(
                        dict(
                            original=original,
                            recovered=original + value,
                            target=original + value,
                            mask=mask,
                            action_noise=torch.zeros(1, 30, 2, 16, 1),
                        ),
                        path,
                    )
                    metadata = dict(
                        id=pair_id,
                        context=str(context),
                        context_sha256=file_sha256(context),
                        split=split,
                        seed=seed,
                    )
                    pairs.append(metadata)
                    save_json(
                        path.parent / "record.json",
                        dict(
                            metadata,
                            pair=str(path),
                            status="completed",
                            fallback=False,
                            source_digest="source",
                            reconstruction_error=0.0,
                        ),
                    )
    save_json(
        root / "manifest.json",
        dict(
            stage="collect",
            source_digest="source",
            jobs=[dict(name="collect", kind="collect", pairs=pairs, submissions=[])],
        ),
    )
    save_json(root / "jobs/collect/summary.json", dict(status="completed"))
    checkpoint = tmp_path / "adapter.pt"
    checkpoint.write_bytes(b"frozen checkpoint")
    return root, checkpoint


class DemoAdapter(torch.nn.Module):
    def forward(self, noise, demo, robot, actions, chunk):
        return noise + demo.mean()


def test_validation_swaps_are_fixed_across_seeds_and_exclude_train_test(collection):
    root, checkpoint = collection
    cases, _ = prepare_cases(root, checkpoint)
    assert len(cases) == 16
    by_context = {}
    for case in cases:
        context = read_json(case["context"])
        assert context["split"] == "val"
        assert by_context.setdefault(case["context"], case["swaps"]) == case["swaps"]
        for swap in case["swaps"]:
            assert swap["same_task"] != context["demo_latent"]
            assert Path(swap["same_task"]).parent.name == case["task"]
            assert Path(swap["different_task"]).parent.name != case["task"]
            assert "val_" in Path(swap["different_task"]).name
    selected = replay_sample(cases, contexts_per_task=2)
    assert len(selected) == 8  # two tasks, two histories, both seeds
    assert selected == replay_sample(list(reversed(cases)), contexts_per_task=2)[::-1]


def test_adapter_reports_demo_effects_and_resumes_without_recomputing(
    collection, tmp_path
):
    root, checkpoint = collection
    cases, inputs = prepare_cases(root, checkpoint)
    spec = dict(
        checkpoint=str(checkpoint),
        inputs=inputs,
        cases=cases,
        repeats=3,
        replay_ids=replay_sample(cases, contexts_per_task=1),
    )
    output = tmp_path / "diagnostics"
    with patch(
        "wan_va.noise_inversion.diagnostics.load_adapter", return_value=DemoAdapter()
    ):
        result = run_adapter_diagnostics(spec, output)
    assert result["pairs"] == 16
    assert result["macro"]["correct"]["mse"] == 0
    assert (
        result["macro"]["different_task"]["mse"]
        > result["macro"]["same_task"]["mse"]
        > 0
    )
    assert len(list(output.glob("cases/*/predictions.pt"))) == 4
    with (
        patch.object(
            DemoAdapter, "forward", side_effect=AssertionError("should resume")
        ),
        patch(
            "wan_va.noise_inversion.diagnostics.load_adapter",
            return_value=DemoAdapter(),
        ),
    ):
        assert run_adapter_diagnostics(spec, output)["tasks"] == result["tasks"]
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input changed"):
        run_adapter_diagnostics(spec, output)


def test_planner_creates_adapter_then_task_replays(collection, tmp_path):
    root, checkpoint = collection
    with patch("experiments.noiseicl.diagnostics.snapshot", return_value="digest"):
        manifest = plan_diagnostics(
            tmp_path / "plan", root, checkpoint, contexts_per_task=2
        )
    assert [job["kind"] for job in manifest["jobs"]] == [
        "adapter_diagnostics",
        "replay",
        "replay",
    ]
    assert all(
        job["depends_on"] == "adapter_diagnostics" for job in manifest["jobs"][1:]
    )
    assert len(manifest["diagnostics"]["preview_ids"]) == 2


class FakeReplayServer:
    def __init__(self, root):
        self.device = "cpu"
        self.dtype = torch.float32
        self.job_config = SimpleNamespace(
            video_state_fp32=True,
            frame_chunk_size=2,
            action_dim=30,
            num_inference_steps=2,
            model_path=str(root / "backbone"),
        )
        self.streaming_vae = SimpleNamespace(feat_cache=[])
        self.calls = []
        self.cache_name = "test"
        self.transformer = lambda *args, **kwargs: self.cache.append(args)

    def _load_or_encode_icl(self, *args):
        return torch.zeros(1, 48, 2, 4, 4), None

    def _reset(self, **kwargs):
        self.use_icl, self.use_text = kwargs["use_icl"], kwargs["use_text"]
        self.chunk_idx = 0
        self.cache = []
        self.latent_height = self.latent_width = 4
        self.action_per_frame = 16

    def _prepare_icl_stream(self, data, *args):
        return data

    def _infer_icl(self, request):
        assert request["video_only"]
        assert not self.use_icl and not self.use_text
        assert torch.all(request["action_noise"] == 17)
        self.calls.append((self.chunk_idx, len(self.cache)))
        self.last_predicted_latents = request["video_noise"].clone() + 2
        if self.chunk_idx == 0:
            self.last_predicted_latents[:, :, :1] = request["initial_latent"]
        self.cache.append("dirty prediction")


@pytest.mark.parametrize("include_same_demo", [False, True])
@pytest.mark.parametrize("chunk", [0, 1])
def test_replay_holds_history_noise_fixed_and_gates_on_oracle(
    tmp_path, monkeypatch, chunk, include_same_demo
):
    monkeypatch.setitem(
        sys.modules,
        "wan_va.modules.icl_model",
        SimpleNamespace(OBSERVATION_CACHE_TYPE=0),
    )
    server = FakeReplayServer(tmp_path)
    initial = tmp_path / "initial.pt"
    torch.save(dict(initial_frame=torch.full((1, 48, 1, 4, 4), 5.0)), initial)
    history = tmp_path / "history.pt"
    torch.save(
        dict(video=torch.zeros(1, 48, 2, 4, 4), actions=torch.zeros(1, 30, 2, 16, 1)),
        history,
    )
    context_path = tmp_path / "context.json"
    save_json(
        context_path,
        dict(
            demo_latent="demo.pt",
            initial=str(initial),
            chunk=chunk,
            history=[str(history)] if chunk else [],
        ),
    )
    original = torch.zeros(1, 48, 2, 4, 4)
    mask = torch.ones_like(original)
    if chunk == 0:
        mask[:, :, :1] = 0
    pair = tmp_path / "pair.pt"
    torch.save(
        dict(
            original=original,
            recovered=original + 3,
            target=original + 5,
            mask=mask,
            action_noise=torch.full((1, 30, 2, 16, 1), 17.0),
        ),
        pair,
    )
    predictions = tmp_path / "predictions.pt"
    predicted = dict(learned=original + 2, wrong_demo=original + 1)
    if include_same_demo:
        predicted["same_demo"] = original + 1.5
    torch.save(predicted, predictions)
    record = dict(
        pair=str(pair),
        seed=11,
        solver_steps=2,
        dtype="torch.float32",
        model_path=server.job_config.model_path,
        reconstruction_error=0.0,
    )
    case = dict(
        id="pair",
        context=str(context_path),
        record=record,
        task="adjust_bottle",
        chunk=chunk,
        inputs={
            str(pair): file_sha256(pair),
            str(context_path): file_sha256(context_path),
        },
    )
    request = dict(
        replay_case=case,
        prediction=str(predictions),
        prediction_sha256=file_sha256(predictions),
        output=str(tmp_path / "output"),
        oracle_atol=1e-4,
        oracle_rtol=0.02,
        preview=False,
    )
    result = replay_pair(server, request)["replay"]
    assert result["metrics"]["oracle"]["mse"] == 0
    assert result["metrics"]["learned"]["mse"] < result["metrics"]["gaussian"]["mse"]
    method_count = 5 if include_same_demo else 4
    assert server.calls == [(chunk, 2 * chunk)] * method_count
    assert replay_pair(server, request)["replay"] == result
    assert len(server.calls) == method_count
    summary = summarize_replays([result])
    assert summary["macro"]["learned"]["mse"] == 1
    if include_same_demo:
        assert summary["macro"]["same_demo"]["mse"] == pytest.approx(2.25)
    sweep_request = dict(
        request,
        output=str(tmp_path / "sweep"),
        scales=[0, 0.25, 0.5, 1],
        reference_metrics=result["metrics"],
    )
    sweep = replay_pair(server, sweep_request)["replay"]
    assert sweep["metrics"]["scale_0.25"]["mse"] == pytest.approx(6.25)
    assert sweep["metrics"]["scale_0.5"]["mse"] == pytest.approx(4)
    sweep_request.update(
        output=str(tmp_path / "bad_control"),
        reference_metrics={"gaussian": {"mse": 100}},
    )
    with pytest.raises(ValueError, match="Repeated gaussian control"):
        replay_pair(server, sweep_request)
    record["reconstruction_error"] = 0.5
    request["output"] = str(tmp_path / "bad_oracle")
    with pytest.raises(ValueError, match="does not match collection"):
        replay_pair(server, request)


def test_previews_decode_each_camera_and_label_all_methods(tmp_path, monkeypatch):
    import imageio.v2 as imageio
    from wan_va.noise_inversion.replay_preview import LABELS, write_preview

    monkeypatch.setitem(
        sys.modules,
        "wan_va.modules.phase_separation",
        SimpleNamespace(
            encode_with_phase_separation=lambda server, function, observation, phase: function(
                observation
            )
        ),
    )

    class VAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(
                latents_mean=[0.0] * 48, latents_std=[1.0] * 48
            )
            self.calls = 0

        def decode(self, latent, **kwargs):
            self.calls += 1
            return (latent[:, :3],)

    def write_video(path, frames, **kwargs):
        assert len(frames) == 2
        assert frames[0].shape == (38, 10, 3)
        Path(path).write_bytes(b"video")

    monkeypatch.setattr(imageio, "mimwrite", write_video)
    server = SimpleNamespace(vae=VAE(), device="cpu", phase_separation=False)
    videos = {name: torch.zeros(1, 48, 2, 2, 6) for name in LABELS}
    write_preview(server, videos, tmp_path / "comparison.mp4")
    assert server.vae.calls == 15
    assert (tmp_path / "comparison.png").is_file()
    assert next(server.vae.parameters()).device.type == "cpu"


def test_diagnostics_report_combines_adapter_and_replay_tables(collection, tmp_path):
    from experiments.noiseicl.diagnostics import diagnostic_report

    root, checkpoint = collection
    with patch("experiments.noiseicl.diagnostics.snapshot", return_value="digest"):
        manifest = plan_diagnostics(
            tmp_path / "plan", root, checkpoint, contexts_per_task=1
        )
    with patch(
        "wan_va.noise_inversion.diagnostics.load_adapter", return_value=DemoAdapter()
    ):
        run_adapter_diagnostics(
            manifest["diagnostics"], tmp_path / "plan/jobs/adapter_diagnostics"
        )
    summary = diagnostic_report(tmp_path / "plan")
    assert summary["planned_validation_pairs"] == 16
    assert summary["planned_replay_pairs"] == 4
    assert summary["completed_replay_pairs"] == 0
    assert (tmp_path / "plan/noise_tasks.csv").is_file()
    assert (tmp_path / "plan/noise_pairs.csv").is_file()


def test_real_adapter_checkpoint_uses_shared_history_inputs(collection, tmp_path):
    from dataclasses import asdict
    from wan_va.noise_inversion.adapter import AdapterConfig, NoiseAdapter

    root, checkpoint = collection
    config = AdapterConfig(width=16, layers=1, heads=2)
    model = NoiseAdapter(config)
    torch.save(dict(config=asdict(config), model=model.state_dict()), checkpoint)
    cases, inputs = prepare_cases(root, checkpoint, repeats=1)
    spec = dict(
        checkpoint=str(checkpoint),
        inputs=inputs,
        cases=cases,
        repeats=1,
        replay_ids=replay_sample(cases, contexts_per_task=1),
    )
    result = run_adapter_diagnostics(spec, tmp_path / "real_adapter")
    for row in result["tasks"]:
        assert row["mse"] == pytest.approx(row["zero_residual_mse"])


@pytest.fixture
def completed_diagnostics(collection, tmp_path):
    root, checkpoint = collection
    output = tmp_path / "completed"
    with patch("experiments.noiseicl.diagnostics.snapshot", return_value="old-source"):
        manifest = plan_diagnostics(output, root, checkpoint, contexts_per_task=1)
    with patch(
        "wan_va.noise_inversion.diagnostics.load_adapter", return_value=DemoAdapter()
    ):
        run_adapter_diagnostics(
            manifest["diagnostics"], output / "jobs/adapter_diagnostics"
        )
    selected = set(manifest["diagnostics"]["replay_ids"])
    for case in manifest["diagnostics"]["cases"]:
        if case["id"] in selected:
            metrics = {
                name: dict(mse=value, relative_error=value / 10)
                for name, value in dict(
                    gaussian=1.0, oracle=0.01, learned=2.0, wrong_demo=3.0
                ).items()
            }
            save_json(
                output / "replay" / case["id"] / "record.json",
                dict(
                    status="completed",
                    id=case["id"],
                    task=case["task"],
                    context=case["context"],
                    chunk=case["chunk"],
                    seed=case["record"]["seed"],
                    metrics=metrics,
                ),
            )
    return output


def test_replay_inspection_groups_seeds_and_bundles_no_tensors(completed_diagnostics):
    import tarfile
    from experiments.noiseicl.inspection import write_inspection
    from wan_va.noise_inversion.replay_inspection import inspect_replays

    before = file_sha256(completed_diagnostics / "manifest.json")
    result = inspect_replays(completed_diagnostics)
    assert len(result["pairs"]) == 4
    assert len(result["contexts"]) == 2
    assert all(row["seeds"] == 2 for row in result["contexts"])
    assert all(
        row["predicted_to_oracle_norm"] == pytest.approx(1) for row in result["pairs"]
    )
    assert all(row["correction_cosine"] == pytest.approx(1) for row in result["pairs"])
    summary = write_inspection(completed_diagnostics, bundle=True)
    assert all(row["context_win_fraction"] == 0 for row in summary["tasks"].values())
    with tarfile.open(summary["bundle"]) as archive:
        names = archive.getnames()
    assert any(name.endswith("contexts.csv") for name in names)
    assert not any(name.endswith((".pt", ".pth")) for name in names)
    assert file_sha256(completed_diagnostics / "manifest.json") == before


def test_strength_plan_reuses_predictions_and_same_cases(
    completed_diagnostics, tmp_path
):
    from experiments.noiseicl.inspection import plan_strength_sweep
    from experiments.noiseicl.reporting import report

    with patch("experiments.noiseicl.inspection.snapshot", return_value="sweep-source"):
        result = plan_strength_sweep(tmp_path / "sweep", completed_diagnostics)
    original = read_json(completed_diagnostics / "manifest.json")
    assert result["stage"] == "strength_sweep"
    assert len(result["jobs"]) == 2  # fixture has two tasks
    assert result["diagnostics"]["replay_ids"] == original["diagnostics"]["replay_ids"]
    assert result["diagnostics"]["cases"] == original["diagnostics"]["cases"]
    assert all(job["kind"] == "replay" for job in result["jobs"])
    assert not result["diagnostics"]["preview_ids"]
    pending = report(tmp_path / "sweep")
    assert pending["completed_pairs"] == 0
    assert len(pending["jobs"]) == 2
    assert (tmp_path / "sweep/strength_pairs.csv").is_file()
    with pytest.raises(ValueError, match="Include scales"):
        plan_strength_sweep(
            tmp_path / "bad_sweep", completed_diagnostics, scales=[0.25, 0.5]
        )


def test_strength_controls_are_exact_and_summary_keeps_all_scales():
    from wan_va.noise_inversion.replay import scaled_noises
    from wan_va.noise_inversion.replay_inspection import summarize_strength

    original = torch.randn(1, 48, 2, 4, 4)
    learned = torch.randn_like(original)
    noises = scaled_noises(
        dict(original=original, recovered=original + 1),
        dict(learned=learned),
        [0, 0.25, 0.5, 1],
    )
    assert torch.equal(noises["gaussian"], original)
    assert torch.equal(noises["learned"], learned)
    assert torch.allclose(noises["scale_0.25"], original + 0.25 * (learned - original))
    with pytest.raises(ValueError, match="distinct finite"):
        scaled_noises(
            dict(original=original, recovered=original),
            dict(learned=learned),
            [float("nan")],
        )
    record = dict(
        id="one",
        task="adjust_bottle",
        context="context.json",
        chunk=0,
        seed=1,
        metrics={
            "gaussian": dict(mse=4.0),
            "learned": dict(mse=8.0),
            "scale_0.25": dict(mse=2.0),
            "scale_0.5": dict(mse=3.0),
        },
    )
    summary = summarize_strength([record], [0, 0.25, 0.5, 1])
    assert summary["macro_mse"]["0.25"] == 2
    assert len(summary["pairs"]) == 4


def test_live_pilot_freezes_checkpoint_validation_demos_and_four_methods(
    collection, tmp_path
):
    from wan_va.noise_inversion.dataset import load_examples
    from experiments.noiseicl.rollouts import plan_rollouts
    from wan_va.noise_inversion.diagnostics import verify_inputs

    dataset, checkpoint = collection
    with patch("experiments.noiseicl.rollouts.snapshot", return_value="source"):
        result = plan_rollouts(tmp_path / "rollouts", dataset, checkpoint, scenes=2)
    assert len(result["jobs"]) == 4
    assert result["adapter"] == str(checkpoint.resolve())
    assert result["correction_scale"] == 0.25
    verify_inputs(result["inputs"])
    val_demos = {
        context["demo_latent"]
        for _, context in load_examples(dataset)
        if context["split"] == "val"
    }
    for job in result["jobs"]:
        assert job["demo_latent"] in val_demos
        assert job["methods"] == ["icl", "control", "oracle", "learned"]
        assert job["depends_on"] is None
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_inputs(result["inputs"])


def test_test_split_swaps_never_use_validation_demos(collection):
    root, checkpoint = collection
    # Give each task a second independent test demo without touching val demos.
    contexts = list((root / "contexts").glob("*.json"))
    for path in contexts:
        context = read_json(path)
        if context["split"] == "train":
            context["split"] = "test"
            save_json(path, context)
    for path in root.glob("pairs/*/record.json"):
        record = read_json(path)
        record["context_sha256"] = file_sha256(record["context"])
        save_json(path, record)
    cases, _ = prepare_cases(root, checkpoint, split="test")
    assert len(cases) == 16
    test_demos = {
        read_json(path)["demo_latent"] for path in contexts
        if read_json(path)["split"] == "test"
    }
    for case in cases:
        assert read_json(case["context"])["split"] == "test"
        assert all(path in test_demos for swap in case["swaps"] for path in swap.values())
    with pytest.raises(ValueError, match="val or test"):
        prepare_cases(root, checkpoint, split="train")


def test_live_test_demos_and_fresh_noise_audit(collection, tmp_path):
    from experiments.noiseicl.rollouts import plan_rollouts

    root, checkpoint = collection
    with pytest.raises(ValueError, match="overlaps collected"):
        plan_rollouts(tmp_path / "overlap", root, checkpoint, seed=11, split="test")
    assert not (tmp_path / "overlap").exists()
    with patch("experiments.noiseicl.rollouts.snapshot", return_value="source"):
        manifest = plan_rollouts(tmp_path / "live", root, checkpoint, seed=9876, split="test")
    assert manifest["split"] == "test"
    assert manifest["seed_audit"]["noise_seed_overlap"] is False
    assert all("test_3.pt" in job["demo_latent"] for job in manifest["jobs"])


def test_strength_tuning_rejects_test_campaign(tmp_path):
    from experiments.noiseicl.inspection import plan_strength_sweep

    source = tmp_path / "test_diagnostics"
    save_json(source / "manifest.json", dict(stage="diagnostics", diagnostics=dict(split="test")))
    with pytest.raises(ValueError, match="never test"):
        plan_strength_sweep(tmp_path / "sweep", source)


def test_direct_validation_strength_has_no_source_replay_dependency(collection, tmp_path):
    from experiments.noiseicl.strength import plan_validation_strength
    from experiments.noiseicl.inspection import strength_report

    dataset, checkpoint = collection
    training = tmp_path / "training"
    save_json(training / "manifest.json", dict(
        settings=dict(cluster="das6"),
        jobs=[dict(name="train", kind="train", dataset=str(dataset))],
    ))
    save_json(training / "jobs/train/summary.json", dict(status="completed", selection_split="val"))
    (training / "jobs/train/adapter.pt").write_bytes(checkpoint.read_bytes())
    output = tmp_path / "direct"
    with patch("experiments.noiseicl.diagnostics.snapshot", return_value="source"):
        manifest = plan_validation_strength(output, training)
    assert manifest["stage"] == "strength_sweep"
    spec = manifest["diagnostics"]
    assert spec["split"] == "val"
    assert spec["scales"] == [0, 0.25, 0.5, 1]
    assert not spec["preview_ids"]
    assert not spec["reference_metrics"]
    assert "source_diagnostics" not in spec
    assert manifest["jobs"][0]["kind"] == "adapter_diagnostics"
    assert all(j["depends_on"] == "adapter_diagnostics" for j in manifest["jobs"][1:])
    assert all(read_json(c["context"])["split"] == "val" for c in spec["cases"])
    report = strength_report(output)
    assert report["completed_pairs"] == 0
    assert report["source_diagnostics"] is None


def test_direct_strength_rejects_bad_scales_before_writing(collection, tmp_path):
    dataset, checkpoint = collection
    with pytest.raises(ValueError, match="Include scales"):
        plan_diagnostics(tmp_path / "invalid", dataset, checkpoint, strength_scales=[0.25, 1])
    assert not (tmp_path / "invalid").exists()


def test_frozen_test_replay_scales_and_four_method_report(collection, tmp_path):
    from wan_va.noise_inversion.replay import summarize_replays

    root, checkpoint = collection
    cases, inputs = prepare_cases(root, checkpoint)
    with patch("experiments.noiseicl.diagnostics.snapshot", return_value="digest"), patch(
        "experiments.noiseicl.diagnostics.prepare_cases", return_value=(cases, inputs)
    ) as prepare:
        manifest = plan_diagnostics(
            tmp_path / "frozen_test", root, checkpoint, split="test",
            replay_scales=[0, 0.5, 1], contexts_per_task=1,
        )
    prepare.assert_called_once_with(root.resolve(), checkpoint.resolve(), 3, 1234, "test")
    assert manifest["stage"] == "diagnostics"
    assert manifest["diagnostics"]["scales"] == [0, 0.5, 1]
    assert manifest["diagnostics"]["split"] == "test"
    metrics = {name: dict(mse=value, relative_error=value) for name, value in (
        ("oracle", 0.01), ("gaussian", 1), ("scale_0.5", 0.5), ("learned", 0.8),
    )}
    result = summarize_replays([dict(task="example", context="history", metrics=metrics)])
    assert set(result["macro"]) == set(metrics)
    assert result["macro"]["scale_0.5"]["mse"] == 0.5
