"""CPU figures from replay and matched-rollout report tables."""

from pathlib import Path
import statistics

LABELS = {
    "gaussian": "Gaussian", "control": "Gaussian", "oracle": "Oracle",
    "learned": "Learned", "scale_0.5": "DiT 0.5", "icl": "ICL",
    "same_demo": "Same-task demo swap", "wrong_demo": "Wrong-task demo swap",
}


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def grouped_tasks(ax, rows, value, ylabel):
    tasks = list(dict.fromkeys(row["task"] for row in rows))
    methods = list(dict.fromkeys(row["method"] for row in rows))
    width = 0.8 / len(methods)
    lookup = {(row["task"], row["method"]): row[value] for row in rows}
    for index, method in enumerate(methods):
        values = [lookup.get((task, method)) for task in tasks]
        ax.bar(
            [i + index * width for i in range(len(tasks))],
            [float("nan") if value is None else value for value in values],
            width, label=LABELS.get(method, method),
        )
    ax.set_xticks(
        [i + width * (len(methods) - 1) / 2 for i in range(len(tasks))],
        tasks, rotation=30, ha="right",
    )
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)


def plot_replay(summary, directory):
    replay = summary["replay"]
    if not replay["tasks"]:
        return
    plt = pyplot()
    methods = list(replay["macro"])
    labels = [LABELS.get(method, method) for method in methods]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(labels, [replay["macro"][method]["mse"] for method in methods])
    axes[0].set_ylabel("Equal-task video latent MSE (lower is better)")
    baseline = replay["macro"]["gaussian"]["mse"]
    axes[0].axhline(baseline, linestyle="--", color="gray")
    reductions = [100 * (1 - replay["macro"][method]["mse"] / baseline)
                  if baseline else float("nan") for method in methods]
    axes[1].bar(labels, reductions)
    axes[1].axhline(0, color="gray", linewidth=1)
    axes[1].set_ylabel("Video MSE reduction vs Gaussian (%)")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        f"{summary['split'].capitalize()} replay — "
        f"{summary['completed_replay_pairs']}/{summary['planned_replay_pairs']} pairs; "
        "noise seeds share histories"
    )
    fig.tight_layout()
    fig.savefig(Path(directory) / "replay_comparison.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(max(10, len({r['task'] for r in replay['tasks']}) * 1.3), 5))
    grouped_tasks(ax, replay["tasks"], "improvement_percent", "Video MSE reduction vs Gaussian (%)")
    ax.axhline(0, color="gray", linewidth=1)
    fig.tight_layout()
    fig.savefig(Path(directory) / "replay_tasks.png", dpi=180)
    plt.close(fig)


def rescue_regression_axes(ax, tables):
    """Paired outcome changes against the Gaussian baseline."""
    from matplotlib.ticker import MaxNLocator

    methods = list(dict.fromkeys(
        row["method"] for row in tables if row["method"] not in ("control", "gaussian")
    ))
    positions = list(range(len(methods)))
    for offset, key, label in ((-0.18, "rescues", "Rescues"), (0.18, "regressions", "Regressions")):
        counts = [sum(row[key] for row in tables if row["method"] == method) for method in methods]
        bars = ax.bar([i + offset for i in positions], counts, 0.36, label=label)
        ax.bar_label(bars, padding=3)
    ax.set_xticks(positions, [LABELS.get(method, method) for method in methods])
    ax.set_title("Rescues and regressions relative to Gaussian")
    ax.set_ylabel("Matched episode count")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(0, max(1, ax.get_ylim()[1]) * 1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)


def plot_rollouts(tables, directory, split=None):
    if not tables:
        return
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(max(9, len({r['task'] for r in tables}) * 1.3), 5))
    grouped_tasks(ax, tables, "success_percent", "Success among completed matched episodes (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"{split or 'Matched'} rollouts — incomplete combinations excluded")
    fig.tight_layout()
    fig.savefig(Path(directory) / "success.png", dpi=180)
    plt.close(fig)
    methods = list(dict.fromkeys(row["method"] for row in tables))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    values, labels = [], []
    for method in methods:
        rows = [row for row in tables if row["method"] == method and row["success_percent"] is not None]
        values.append(statistics.mean(row["success_percent"] for row in rows) if rows else float("nan"))
        valid = sum(row["valid"] for row in rows)
        planned = sum(row["planned"] for row in tables if row["method"] == method)
        labels.append(f"{LABELS.get(method, method)}\n{valid}/{planned} matched")
    axes[0].bar(labels, values)
    axes[0].set_ylabel("Equal-task success (%)")
    axes[0].set_ylim(0, 105)
    rescue_regression_axes(axes[1], tables)
    fig.suptitle("Descriptive results; repeated noise seeds are not independent scenes")
    fig.tight_layout()
    fig.savefig(Path(directory) / "success_summary.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    rescue_regression_axes(ax, tables)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(Path(directory) / f"rescues_regressions.{extension}", dpi=200)
    plt.close(fig)
