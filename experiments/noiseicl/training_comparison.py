"""CPU-only noise-MSE comparisons from saved training logs and summaries."""

import math
from pathlib import Path

from experiments.io import write_csv
from wan_va.noise_inversion.dataset import read_lines
from wan_va.noise_inversion.records import read_json, save_json


def load_training_run(campaign):
    """Read small metadata files; never open checkpoints or dataset tensors."""
    campaign = Path(campaign)
    summary = read_json(campaign / "jobs/train/summary.json")
    if summary.get("status") != "completed" or summary.get("selection_split") != "val":
        raise ValueError(f"Expected completed validation-selected training: {campaign}")
    history = read_lines(campaign / "jobs/train/training.jsonl")
    if not history or not summary.get("test"):
        raise ValueError(f"Missing validation history or test metrics: {campaign}")
    if any(row.get("selection_split") != "val" for row in history):
        raise ValueError(f"History must contain validation metrics: {campaign}")
    # A resumed run can repeat a step. Keep its final recorded measurement.
    by_step = {row["step"]: row for row in history}
    history = [by_step[step] for step in sorted(by_step)]
    return dict(campaign=str(campaign), summary=summary, history=history)


def comparison_tables(runs, labels):
    """Require matching baseline measurements before sharing a Gaussian control."""
    curves, final = [], []
    reference = runs[0]["summary"]
    for run, label in zip(runs, labels):
        summary = run["summary"]
        for split, key in (("val", "selected_metrics"), ("test", "test")):
            metrics, expected = summary[key], reference[key]
            if metrics["count"] != expected["count"] or not math.isclose(
                metrics["zero_residual_mse"], expected["zero_residual_mse"], rel_tol=1e-8
            ):
                raise ValueError(f"{split} controls differ; use the same evaluation pairs")
            final.append(dict(model=label, split=split, **metrics))
        for row in run["history"]:
            curves.append(dict(model=label, step=row["step"], **row["selection"]))
    for split, key in (("val", "selected_metrics"), ("test", "test")):
        metrics = reference[key]
        final.append(dict(model="Gaussian", split=split, mse=metrics["zero_residual_mse"],
                          zero_residual_mse=metrics["zero_residual_mse"], count=metrics["count"]))
    return curves, final


def plot_comparison(curves, final, labels, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label in labels:
        rows = [row for row in curves if row["model"] == label]
        ax.plot([row["step"] for row in rows], [row["mse"] for row in rows], label=label)
    baseline = next(row["mse"] for row in final if row["model"] == "Gaussian" and row["split"] == "val")
    ax.axhline(baseline, color="black", linestyle="--", label="Gaussian")
    ax.set(xlabel="Training step", ylabel="Validation noise MSE", title="Adapter validation accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "validation_mse.png", dpi=160)
    plt.close(fig)

    rows = [row for row in final if row["split"] == "test"]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar([row["model"] for row in rows], [row["mse"] for row in rows])
    ax.bar_label(bars, fmt="%.4f")
    ax.set(ylabel="Test noise MSE", title="Selected adapters versus original Gaussian noise")
    ax.set_ylim(0, max(row["mse"] for row in rows) * 1.15)
    fig.tight_layout()
    fig.savefig(output / "test_mse.png", dpi=160)
    plt.close(fig)


def compare_training(campaigns, output, labels=None):
    labels = labels or [Path(path).name for path in campaigns]
    if (
        not campaigns
        or len(labels) != len(campaigns)
        or len(set(labels)) != len(labels)
        or "Gaussian" in labels
    ):
        raise ValueError("Provide campaigns with distinct labels other than Gaussian")
    runs = [load_training_run(path) for path in campaigns]
    curves, final = comparison_tables(runs, labels)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "validation_mse.csv", curves)
    write_csv(output / "final_mse.csv", final)
    plot_comparison(curves, final, labels, output)
    result = dict(campaigns=[run["campaign"] for run in runs], metrics=final,
                  note="Noise MSE against saved inversion targets; not video quality or task success.")
    save_json(output / "training_comparison.json", result)
    return result
