"""Large collection settings retain unique seeds and grouped split isolation."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from experiments.noiseicl.preparation import prepare_collection


@pytest.fixture
def recordings(tmp_path):
    rows = []
    for task in ("adjust_bottle", "beat_block_hammer"):
        for demo in range(6):
            folder = tmp_path / task / str(demo)
            (folder / "history").mkdir(parents=True)
            for name in ("demo.pt", "initial.pt", "history/chunk_0000.pt"):
                (folder / name).touch()
            rows.append(
                dict(
                    task=task,
                    trajectory_id=str(demo),
                    scene_id=str(demo),
                    simulator_seed=None,
                    demo_id=str(demo),
                    demo_latent=str(folder / "demo.pt"),
                    initial=str(folder / "initial.pt"),
                    history=str(folder / "history"),
                    chunk_count=2,
                )
            )
    source = tmp_path / "trajectories.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows))
    return source


def test_fifty_seeds_keep_short_histories_and_all_splits(recordings, tmp_path):
    output, campaign = tmp_path / "index", tmp_path / "campaign"
    with patch("experiments.noiseicl.planning.snapshot", return_value="source"):
        summary = prepare_collection(
            recordings,
            output,
            campaign,
            ["adjust_bottle", "beat_block_hammer"],
            trajectories_per_task=6,
        )
    assert summary["contexts"] == 24
    assert summary["pairs"] == 1200
    assert summary["pair_ceiling"] == 6000
    assert all(row["history_shortfall"] == 48 for row in summary["tasks"].values())
    manifest = json.loads((campaign / "manifest.json").read_text())
    pairs = [pair for job in manifest["jobs"] for pair in job["pairs"]]
    assert len({pair["id"] for pair in pairs}) == 1200
    groups, seeds = {}, {}
    for pair in pairs:
        context = json.loads(Path(pair["context"]).read_text())
        assert groups.setdefault(context["demo_latent"], pair["split"]) == pair["split"]
        seeds.setdefault(context["id"], set()).add(pair["seed"])
    assert all(len(values) == 50 for values in seeds.values())
    assert set(groups.values()) == {"train", "val", "test"}


def test_missing_trajectories_fail_before_outputs(recordings, tmp_path):
    with pytest.raises(ValueError, match="requested 50 trajectories, found 6"):
        prepare_collection(
            recordings, tmp_path / "index", tmp_path / "campaign", ["adjust_bottle"]
        )
    assert not (tmp_path / "index").exists()
    assert not (tmp_path / "campaign").exists()


def test_published_pairings_include_every_demo_not_only_fixed_references():
    from wan_va.noise_inversion.pairings import robotwin_pairings

    manifest = dict(
        samples=[
            dict(
                status_info=dict(
                    video_rel_path=f"adjust_bottle-clean/videos/episode_{i:06d}.mp4"
                ),
                human_video_path=f"human_data/robotwin/demo_{i}/video.mp4",
            )
            for i in range(50)
        ]
    )
    pairs = robotwin_pairings(manifest, ["adjust_bottle"])
    assert len(set(pairs.values())) == 50
    assert not robotwin_pairings(manifest, ["open_microwave"])


def test_fifty_recordings_can_share_nineteen_human_demos(tmp_path):
    rows = []
    for number in range(50):
        root = tmp_path / f"recording_{number}"
        (root / "history").mkdir(parents=True)
        (root / "initial.pt").touch()
        (root / "history/chunk_0000.pt").touch()
        demo = tmp_path / f"demo_{number % 19}.pt"
        demo.touch()
        rows.append(
            dict(
                task="grab_roller",
                trajectory_id=str(number),
                scene_id=str(number),
                simulator_seed=None,
                demo_id=str(number % 19),
                demo_latent=str(demo),
                initial=str(root / "initial.pt"),
                history=str(root / "history"),
                chunk_count=2,
            )
        )
    source = tmp_path / "trajectories.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows))
    with patch("experiments.noiseicl.planning.snapshot", return_value="source"):
        result = prepare_collection(
            source, tmp_path / "index", tmp_path / "campaign", ["grab_roller"]
        )
    assert result["pairs"] == 5000
    assert result["tasks"]["grab_roller"]["selected_demos"] == 19
    assert result["tasks"]["grab_roller"]["selected_trajectories"] == 50
    contexts = json.loads((tmp_path / "index/index.json").read_text())["contexts"]
    groups = {}
    for entry in contexts:
        context = json.loads(Path(entry["path"]).read_text())
        assert (
            groups.setdefault(context["demo_latent"], context["split"])
            == context["split"]
        )
    assert set(groups.values()) == {"train", "val", "test"}
