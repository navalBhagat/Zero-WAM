"""CPU plots of validation correction-strength replay reports."""

from collections import defaultdict
from pathlib import Path
import statistics


def plot_strength(summary, results, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not summary["macro_mse"]:
        return
    macro = {float(scale): value for scale, value in summary["macro_mse"].items()}
    scales = sorted(macro)
    values = [macro[scale] for scale in scales]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.plot(scales, values, "o-", label="Learned correction")
    baseline = macro.get(0)
    if baseline is not None:
        ax.axhline(baseline, linestyle="--", color="gray", label="Gaussian")
    oracle = defaultdict(list)
    for result in results:
        metric = result["metrics"].get("oracle")
        if metric is not None:
            oracle[result["task"]].append(metric["mse"])
    if oracle:
        value = statistics.mean(statistics.mean(rows) for rows in oracle.values())
        ax.axhline(value, linestyle=":", color="green", label="Inversion oracle")
    ax.set_ylabel("Equal-task video latent MSE (lower is better)")
    ax.legend(fontsize=8)
    tasks = defaultdict(list)
    for row in summary["tasks"]:
        tasks[row["task"]].append(row)
    for task, rows in sorted(tasks.items()):
        rows = sorted(rows, key=lambda row: row["scale"])
        axes[1].plot(
            [row["scale"] for row in rows],
            [row["reduction_percent"] for row in rows], "o-",
            label=task, markersize=3,
        )
    axes[1].axhline(0, linestyle="--", color="gray")
    axes[1].set_ylabel("Video MSE reduction vs Gaussian (%)")
    axes[1].legend(fontsize=6)
    for ax in axes:
        ax.set_xlabel("Correction strength")
        ax.set_xticks(scales)
        ax.grid(alpha=0.2)
    fig.suptitle(
        f"Validation strength sweep — {summary['completed_pairs']}/"
        f"{summary['planned_pairs']} replay pairs"
    )
    fig.tight_layout()
    fig.savefig(Path(directory) / "strength_sweep.png", dpi=180)
    plt.close(fig)
