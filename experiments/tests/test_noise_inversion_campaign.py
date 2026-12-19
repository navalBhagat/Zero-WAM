"""Five-stage plans, leakage boundaries and bounded Slurm submission."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.noiseicl.config import Settings
from wan_va.noise_inversion.dataset import index_contexts
from experiments.noiseicl.planning import plan
from experiments.noiseicl.submission import submit
from experiments.noiseicl.reporting import report
from experiments.runtime.records import save_json


def trajectory_index(root):
    records = []
    for task in range(3):
        for number in range(3):
            source = root / f"source_{task}_{number}"
            (source / "history").mkdir(parents=True)
            for name in ("initial.pt", "demo.pt", "history/chunk_0000.pt"):
                (source / name).touch()
            records.append(
                dict(
                    task=f"seen_{task}",
                    trajectory_id=str(number),
                    scene_id=str(number),
                    simulator_seed=100000 + number,
                    demo_id=str(number),
                    demo_latent=str(source / "demo.pt"),
                    initial=str(source / "initial.pt"),
                    history=str(source / "history"),
                    chunk_count=2,
                )
            )
    manifest = root / "trajectories.jsonl"
    manifest.write_text("\n".join(map(json.dumps, records)))
    index_contexts(
        manifest, root / "index", points=2, task_limit=3, trajectories_per_task=3
    )
    return root / "index/index.json"


def test_five_campaigns_and_training_dependencies(tmp_path):
    contexts = trajectory_index(tmp_path)
    with patch(
        "experiments.noiseicl.planning.snapshot",
        side_effect=lambda path: path.write_text("snapshot") and "digest",
    ):
        for stage, count in ((1, 7), (2, 140), (3, 2), (4, 2)):
            manifest = plan(
                tmp_path / f"stage{stage}",
                Settings(stage=stage, scene_count=20 if stage == 2 else 1),
                contexts=contexts if stage > 2 else None,
            )
            assert len(manifest["jobs"]) == count
            if stage == 4:
                seeds = [
                    pair["seed"] for item in manifest["jobs"] for pair in item["pairs"]
                ]
                assert len(seeds) == len(set(seeds))
                for job in manifest["jobs"]:
                    save_json(
                        tmp_path / "stage4/jobs" / job["name"] / "summary.json",
                        dict(status="completed"),
                    )
                    for pair in job["pairs"]:
                        save_json(
                            tmp_path / "stage4/pairs" / pair["id"] / "record.json",
                            dict(
                                pair,
                                status="completed",
                                reconstruction_error=0.01,
                                seconds=1,
                                fallback=False,
                            ),
                        )
            report(tmp_path / f"stage{stage}")
        manifest = plan(
            tmp_path / "stage5", Settings(stage=5), dataset=tmp_path / "stage4"
        )
    assert manifest["jobs"][0]["kind"] == "train"
    assert any(job["name"].startswith("seen_") for job in manifest["jobs"])
    with (
        patch(
            "experiments.noiseicl.submission.fingerprint", return_value=("digest", {})
        ),
        patch(
            "experiments.noiseicl.submission.subprocess.check_output",
            side_effect=["123", "124"],
        ) as sbatch,
    ):
        assert submit(tmp_path / "stage5", limit=2) == ["123", "124"]
    assert "--dependency=afterok:123" in sbatch.call_args_list[1].args[0]


def test_unseen_tasks_cannot_enter_context_index(tmp_path):
    source = tmp_path / "bad.jsonl"
    row = dict(
        task="open_microwave",
        trajectory_id="1",
        scene_id="1",
        simulator_seed=1,
        demo_id="1",
        demo_latent="x",
        initial="x",
        history="x",
        chunk_count=2,
    )
    source.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Unseen task"):
        index_contexts(source, tmp_path / "index", task_limit=1)


def test_array_submission_is_throttled_and_retries_keep_task_mapping(tmp_path):
    directory = tmp_path / "signal"
    directory.mkdir()
    jobs = [dict(name=f"task_{i}", submissions=[], depends_on=None) for i in range(7)]
    save_json(
        directory / "manifest.json",
        dict(source_digest="digest", settings=dict(cluster="das6", hours=3), jobs=jobs),
    )
    with (
        patch(
            "experiments.noiseicl.submission.fingerprint", return_value=("digest", {})
        ),
        patch(
            "experiments.noiseicl.submission.subprocess.check_output",
            side_effect=["123", "124"],
        ) as sbatch,
    ):
        assert submit(directory, limit=7, max_concurrent=5) == [
            f"123_{i}" for i in range(7)
        ]
        assert "--array=0-6%5" in sbatch.call_args.args[0]
        mapping = Path(sbatch.call_args.kwargs["env"]["NOISE_ARRAY_MAP"])
        assert json.loads(mapping.read_text()) == [f"task_{i}" for i in range(7)]
        assert submit(directory, limit=7, max_concurrent=5) == []
        save_json(directory / "jobs/task_0/summary.json", dict(status="completed"))
        with patch("experiments.noiseicl.submission.active", return_value=False):
            assert submit(directory, limit=7, retry=True, max_concurrent=5) == [
                f"124_{i}" for i in range(6)
            ]
        assert json.loads(mapping.read_text()) == [f"task_{i}" for i in range(7)]
        assert "--array=0-5%5" in sbatch.call_args.args[0]


def test_combined_reports_pair_within_campaign_and_keep_scenes_clustered(tmp_path):
    from experiments.io import write_csv

    sources = []
    for index in range(2):
        source = tmp_path / f"seed_{index}"
        source.mkdir()
        sources.append(source)
        # Opposite controls across seeds reveal accidental scene-only matching.
        write_csv(
            source / "trials.csv",
            [
                dict(
                    task="task",
                    scene=1,
                    method=method,
                    matched_complete=True,
                    status="completed",
                    success=success,
                    fallback=False,
                )
                for method, success in [("control", index == 0), ("oracle", index == 1)]
            ],
        )
        write_csv(
            source / "timing.csv",
            [dict(job="trial", kind="evaluate", status="completed", gpu_hours=1)],
        )
    result = report(tmp_path / "combined", campaigns=sources)
    oracle = next(row for row in result["success"] if row["method"] == "oracle")
    assert oracle["valid"] == 2
    assert oracle["rescues"] == oracle["regressions"] == 1
    assert oracle["gain_percent"] == 0
    assert oracle["paired_scene_ci_low"] == oracle["paired_scene_ci_high"] == 0
    with pytest.raises(ValueError, match="distinct"):
        report(tmp_path / "combined", campaigns=[sources[0], sources[0]])


def test_replay_array_can_follow_a_completed_adapter_dependency(tmp_path):
    directory = tmp_path / "diagnostics"
    save_json(
        directory / "manifest.json",
        dict(
            source_digest="digest",
            settings=dict(cluster="das6", hours=3),
            jobs=[
                dict(name="adapter_diagnostics", submissions=[]),
                dict(
                    name="replay_task", depends_on="adapter_diagnostics", submissions=[]
                ),
            ],
        ),
    )
    save_json(
        directory / "jobs/adapter_diagnostics/summary.json", dict(status="completed")
    )
    with (
        patch(
            "experiments.noiseicl.submission.fingerprint", return_value=("digest", {})
        ),
        patch(
            "experiments.noiseicl.submission.subprocess.check_output",
            return_value="456",
        ) as sbatch,
    ):
        assert submit(directory, limit=5, max_concurrent=2) == ["456_0"]
    mapping = Path(sbatch.call_args.kwargs["env"]["NOISE_ARRAY_MAP"])
    assert json.loads(mapping.read_text()) == ["replay_task"]


def test_direct_strength_submits_adapter_then_dependent_throttled_array(tmp_path):
    from experiments.noiseicl.strength import submit_validation_strength

    directory = tmp_path / "direct"
    save_json(directory / "manifest.json", dict(
        source_digest="digest", settings=dict(cluster="das6", hours=3),
        jobs=[dict(name="adapter_diagnostics", submissions=[])] + [
            dict(name=f"sweep_{task}", depends_on="adapter_diagnostics", submissions=[])
            for task in ("one", "two")
        ],
    ))
    with patch("experiments.noiseicl.submission.fingerprint", return_value=("digest", {})), patch(
        "experiments.noiseicl.submission.subprocess.check_output", side_effect=["123", "456"]
    ) as sbatch:
        result = submit_validation_strength(directory, max_concurrent=2)
    assert result == dict(adapter=["123"], sweeps=["456_0", "456_1"])
    command = sbatch.call_args_list[1].args[0]
    assert command.index("--dependency=afterok:123") < len(command) - 1
    assert command[-1].endswith("noiseicl.sbatch")
    assert "--array=0-1%2" in sbatch.call_args_list[1].args[0]
    mapping = Path(sbatch.call_args_list[1].kwargs["env"]["NOISE_ARRAY_MAP"])
    assert json.loads(mapping.read_text()) == ["sweep_one", "sweep_two"]


def test_training_plan_can_explicitly_skip_dataset_audit(tmp_path):
    from experiments.noiseicl.planning import training_jobs

    settings = Settings(stage=5, training_only=True, skip_dataset_audit=True)
    settings.validate()
    root = tmp_path / "dataset"
    with patch("experiments.noiseicl.planning.completed_collection", return_value=root), patch(
        "wan_va.noise_inversion.quality.inspect_dataset"
    ) as audit:
        jobs = training_jobs(settings, root)
    audit.assert_not_called()
    assert jobs[0]["dataset"] == str(root)
    with pytest.raises(ValueError, match="requires stage 5"):
        Settings(stage=1, skip_dataset_audit=True).validate()
