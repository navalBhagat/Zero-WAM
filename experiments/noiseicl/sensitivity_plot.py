"""One combined validation noise-sensitivity figure for all replay tasks."""

from collections import defaultdict


def plot_sensitivity(directory, tasks, macro, completed, planned):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = defaultdict(list)
    for row in tasks:
        grouped[row["task"]].append(row)
    fig, axis = plt.subplots(figsize=(10, 6))
    colors = plt.get_cmap("tab10")
    for index, (task, rows) in enumerate(sorted(grouped.items())):
        rows = sorted(rows, key=lambda row: row["delta_rms"])
        axis.plot(
            [row["delta_rms"] for row in rows],
            [row["video_mse"] for row in rows],
            marker="o", markersize=4, color=colors(index % 10),
            label=task.replace("_", " "), alpha=0.8,
        )
    axis.plot(
        [row["delta_rms"] for row in macro],
        [row["video_mse"] for row in macro],
        color="black", linewidth=3, linestyle="--", label="Equal-task mean",
    )
    axis.set(
        xlabel="Perturbation size (delta RMS)",
        ylabel="Video latent MSE relative to unperturbed ICL",
        title=f"ICL noise sensitivity — validation ({completed}/{planned} pairs)",
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.text(0.1, 0.02, "Signs and seeds averaged within history; histories averaged within task.", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"sensitivity_sweep.{suffix}", dpi=180)
    plt.close(fig)
