"""Closed-loop campaign sequencing treats task failure as a completed trial."""

import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from experiments.noiseicl.config import Settings
from experiments.noiseicl.execution import evaluate
from experiments.runtime.records import save_json


def trial_job():
    return dict(
        name="cup",
        task="place_empty_cup",
        scene=100000,
        methods=["icl", "control", "oracle"],
    )


def completed_client(command, *, env, **kwargs):
    output = Path(command[-2])
    method = env["NOISE_METHOD"]
    save_json(
        output / "config.json",
        dict(
            episodes=[
                dict(
                    status="completed",
                    success=False,
                    simulator_seed=100001,
                    task_instruction=env.get("NOISE_INSTRUCTION", "Put the cup down"),
                    rollout_chunks=2,
                    simulator_action_count=32,
                    server=dict(
                        noise_method=method,
                        use_text=method == "icl",
                        use_icl=method == "icl",
                        cached_caption_used=method == "icl",
                        model_text="",
                        target_text_source="empty",
                    ),
                )
            ]
        ),
    )
    noise = output / "noise"
    noise.mkdir(exist_ok=True)
    (noise / "chunks.jsonl").write_text(
        "\n".join(
            json.dumps(dict(reconstruction_error=0.01 if method == "oracle" else None))
            for _ in range(2)
        )
    )


def test_failed_icl_episode_still_runs_control_and_online_oracle_and_resumes(tmp_path):
    manifest = dict(settings=Settings(stage=1).to_dict())
    with patch(
        "experiments.noiseicl.execution.subprocess.run", side_effect=completed_client
    ) as client:
        result = evaluate(tmp_path, manifest, trial_job())
        assert result["status"] == "completed"
        assert len(client.call_args_list) == 3
        for call in client.call_args_list[1:]:
            assert call.kwargs["env"]["NOISE_INSTRUCTION"] == "Put the cup down"
            assert call.kwargs["env"]["NOISE_REFERENCE_EPISODE"].endswith("/icl")
            assert call.kwargs["timeout"] == 7200
        evaluate(tmp_path, manifest, trial_job())
        assert len(client.call_args_list) == 3
    assert all(not row["success"] for row in result["methods"].values())


def test_runtime_error_stops_before_spending_on_remaining_methods(tmp_path):
    def launch(command, **kwargs):
        if kwargs["env"]["NOISE_METHOD"] == "control":
            raise subprocess.CalledProcessError(1, command)
        completed_client(command, **kwargs)

    with patch(
        "experiments.noiseicl.execution.subprocess.run", side_effect=launch
    ) as client:
        result = evaluate(
            tmp_path, dict(settings=Settings(stage=1).to_dict()), trial_job()
        )
    assert result["status"] == "incomplete"
    assert len(client.call_args_list) == 2
    assert "oracle" not in result["methods"]


def test_live_adapter_checkpoint_and_scale_reach_every_method_client(tmp_path):
    seen_envs = []

    def launch(command, **kwargs):
        env = kwargs["env"]
        seen_envs.append(env)
        completed_client(command, **kwargs)
        output = Path(command[-2])
        path = output / "noise/chunks.jsonl"
        path.write_text(
            "\n".join(
                json.dumps(
                    dict(
                        reconstruction_error=(
                            0.01 if env["NOISE_METHOD"] == "oracle" else None
                        ),
                        seconds=2,
                        fallback=False,
                        correction_scale=(
                            float(env["NOISE_CORRECTION_SCALE"])
                            if env["NOISE_METHOD"] == "learned"
                            else None
                        ),
                    )
                )
                for _ in range(2)
            )
        )

    job = dict(
        trial_job(),
        demo_latent="validation_demo.pth",
        methods=["icl", "control", "oracle", "learned"],
    )
    manifest = dict(
        settings=Settings(stage=5).to_dict(),
        adapter="/fixed/adapter.pt",
        correction_scale=0.25,
    )
    with patch("experiments.noiseicl.execution.subprocess.run", side_effect=launch):
        result = evaluate(tmp_path, manifest, job)
    assert result["status"] == "completed"
    assert len(seen_envs) == 4
    assert seen_envs[-1]["NOISE_ADAPTER"] == "/fixed/adapter.pt"
    assert all(env["NOISE_DEMO_LATENT"] == "validation_demo.pth" for env in seen_envs)
    assert all(env["NOISE_CORRECTION_SCALE"] == "0.25" for env in seen_envs)
    assert result["methods"]["learned"]["mean_chunk_seconds"] == 2


def test_retry_reuses_completed_reference_and_configured_timeout(tmp_path):
    manifest = dict(settings=Settings(stage=1).to_dict(), episode_timeout_seconds=9000)

    def fail_oracle(command, **kwargs):
        if kwargs["env"]["NOISE_METHOD"] == "oracle":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        completed_client(command, **kwargs)

    with patch("experiments.noiseicl.execution.subprocess.run", side_effect=fail_oracle):
        assert evaluate(tmp_path, manifest, trial_job())["status"] == "incomplete"
    with patch("experiments.noiseicl.execution.subprocess.run", side_effect=completed_client) as client:
        assert evaluate(tmp_path, manifest, trial_job())["status"] == "completed"
    assert client.call_count == 1
    assert client.call_args.kwargs["env"]["NOISE_METHOD"] == "oracle"
    assert client.call_args.kwargs["env"]["NOISE_REFERENCE_EPISODE"].endswith("/icl")
    assert client.call_args.kwargs["timeout"] == 9000


def test_per_job_noise_seed_reaches_trial_path_and_client(tmp_path):
    job = dict(trial_job(), sampling_seed=910003)
    manifest = dict(settings=Settings(stage=1).to_dict(), fixed_scenes=True)
    with patch("experiments.noiseicl.execution.subprocess.run", side_effect=completed_client) as client:
        result = evaluate(tmp_path, manifest, job)
    assert result["status"] == "completed"
    assert result["sampling_seed"] == 910003
    for call in client.call_args_list:
        assert call.kwargs["env"]["SAMPLING_SEED"] == "910003"
        assert call.kwargs["env"]["NOISE_FIXED_SCENES"] == "1"
        assert "noise_910003" in call.args[0][-2]
