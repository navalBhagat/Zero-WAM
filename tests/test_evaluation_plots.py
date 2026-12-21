"""Report plots render four replay methods and incomplete rollout results."""

from PIL import Image

from experiments.plots.evaluation import plot_replay, plot_rollouts


def test_four_way_replay_and_rollout_figures(tmp_path):
    methods = {"gaussian": 1.0, "scale_0.5": 0.8, "learned": 1.1, "oracle": 0.01}
    replay = dict(
        macro={method: dict(mse=value) for method, value in methods.items()},
        tasks=[dict(task="example", method=method, improvement_percent=100 * (1 - value))
               for method, value in methods.items()],
    )
    plot_replay(dict(
        replay=replay, split="test", completed_replay_pairs=10, planned_replay_pairs=20,
    ), tmp_path)
    tables = [dict(
        task=task, method=method, success_percent=50 if task == "complete" else None,
        valid=2 if task == "complete" else 0, planned=2, rescues=1, regressions=1,
    ) for task in ("complete", "pending") for method in ("control", "learned")]
    plot_rollouts(tables, tmp_path, "unseen")
    for name in ("replay_comparison.png", "replay_tasks.png", "success.png", "success_summary.png"):
        with Image.open(tmp_path / name) as figure:
            assert figure.width > 500 and figure.height > 300
    empty = tmp_path / "empty"
    plot_replay(dict(replay=dict(tasks=[])), empty)
    plot_rollouts([], empty)
    assert not empty.exists()
