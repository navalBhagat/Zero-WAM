"""Learned-only reruns preserve matched controls without executing them."""

import json
from pathlib import Path

import pytest

from experiments.noiseicl.config import Settings
from experiments.noiseicl.execution import evaluate
from experiments.noiseicl.learned_rerun import plan_learned_rerun
from wan_va.noise_inversion.records import read_json, save_json


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    demo = tmp_path / "demo.pt"
    demo.write_bytes(b"demo")
    job = dict(name="task_300000", kind="evaluate", task="task", scene=300000,
               demo_latent=str(demo), reserved_scenes=[300000],
               methods=["icl", "control", "oracle", "learned"], submissions=[])
    sampler = dict(model_path="/model", transformer_dtype="torch.bfloat16",
                   video_state_dtype="torch.float32", video_inference_steps=50,
                   action_inference_steps=10, frame_chunk_size=2, sampling_seed=7654321)
    trial = root / "trials/task/scene_300000_noise_7654321"
    for method in ("icl", "control", "oracle"):
        metadata = dict(sampler, noise_method=method, use_text=method == "icl",
                        use_icl=method == "icl", cached_caption_used=method == "icl",
                        model_text="", target_text_source="empty")
        save_json(trial / method / "config.json", dict(episodes=[dict(
            status="completed", success=method != "oracle", simulator_seed=300000,
            task_instruction="Move the object.", rollout_chunks=1, server=metadata,
        )]))
        log = trial / method / "noise/chunks.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(dict(reconstruction_error=None, seconds=1)) + "\n")
    save_json(trial.parent / "scenes.json", dict(slots={"300000": dict(accepted_seed=300000)}))
    save_json(root / "jobs/task_300000/summary.json", dict(status="completed"))
    save_json(root / "manifest.json", dict(
        stage="rollouts", source_digest="old-code", split="test", inputs={}, jobs=[job],
        settings=Settings(stage=5, scene_count=1, scene_start=300000,
                          sampling_seed=7654321).to_dict(),
    ))
    checkpoint = tmp_path / "vit.pt"
    checkpoint.write_bytes(b"checkpoint")
    return root, checkpoint, sampler


@pytest.mark.parametrize("sampler_mismatch", [False, True])
def test_only_learned_episode_executes_and_controls_keep_provenance(
    source, tmp_path, monkeypatch, sampler_mismatch
):
    root, checkpoint, sampler = source
    monkeypatch.setattr("experiments.noiseicl.learned_rerun.snapshot", lambda path: "new-code")
    target = tmp_path / "rerun"
    manifest = plan_learned_rerun(target, root, checkpoint)
    job = manifest["jobs"][0]
    assert job["run_methods"] == ["learned"]
    assert manifest["correction_scale"] == 0.5
    assert not (target / "trials/task/scene_300000_noise_7654321/learned").exists()
    calls = []

    def run(command, **kwargs):
        env = kwargs["env"]
        calls.append(env["NOISE_METHOD"])
        assert env["NOISE_METHOD"] == "learned"
        assert env["NOISE_INSTRUCTION"] == "Move the object."
        assert env["NOISE_CORRECTION_SCALE"] == "0.5"
        assert Path(env["NOISE_REFERENCE_EPISODE"]).name == "icl"
        noise = Path(env["NOISE_OUTPUT"])
        noise.mkdir()
        metadata = dict(sampler, noise_method="learned", use_text=False, use_icl=False,
                        cached_caption_used=False, model_text="", target_text_source="empty")
        if sampler_mismatch:
            metadata["video_inference_steps"] += 1
        save_json(noise.parent / "config.json", dict(episodes=[dict(
            status="completed", success=True, simulator_seed=300000,
            task_instruction="Move the object.", rollout_chunks=1, server=metadata,
        )]))
        (noise / "chunks.jsonl").write_text(json.dumps(dict(
            reconstruction_error=None, seconds=1, correction_scale=0.5,
        )) + "\n")

    monkeypatch.setattr("experiments.noiseicl.execution.subprocess.run", run)
    if sampler_mismatch:
        with pytest.raises(ValueError, match="sampler differs"):
            evaluate(target, manifest, job)
        assert calls == ["learned"]
        return
    result = evaluate(target, manifest, job)
    assert calls == ["learned"]
    assert result["status"] == "completed"
    for method in ("icl", "control", "oracle"):
        assert result["methods"][method]["reused_from"].startswith(str(root))
    assert read_json(root / "manifest.json")["source_digest"] == "old-code"
    save_json(target / "jobs" / job["name"] / "summary.json", result)
    from experiments.noiseicl.reporting import report
    reported = report(target)
    assert len(reported["success"]) == 4
    analysis = read_json(target / "analysis.json")
    assert analysis["reused_control_episodes"] == 3
    assert analysis["reused_controls_from"] == str(root)


def test_missing_reused_control_never_launches_a_replacement(source, tmp_path, monkeypatch):
    root, checkpoint, _ = source
    monkeypatch.setattr("experiments.noiseicl.learned_rerun.snapshot", lambda path: "new-code")
    target = tmp_path / "rerun"
    manifest = plan_learned_rerun(target, root, checkpoint)
    job = manifest["jobs"][0]
    (target / "trials/task/scene_300000_noise_7654321/icl/config.json").unlink()
    monkeypatch.setattr("experiments.noiseicl.execution.subprocess.run",
                        lambda *args, **kwargs: pytest.fail("must not execute controls"))
    with pytest.raises(FileNotFoundError):
        evaluate(target, manifest, job)
