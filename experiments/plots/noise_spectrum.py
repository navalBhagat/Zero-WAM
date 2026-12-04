"""Figure-3-style noise comparison; no model, CUDA, or context tensors needed.

Run with ``python -m experiments.plots.noise_spectrum --help``.
Reference: https://arxiv.org/html/2412.03895v1 (Figure 3).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def spatial_statistics(original, recovered, bins=32):
    """Return radial means and energy fractions for [planes, H, W] arrays.

    Full orthonormal FFTs avoid one-sided spectrum multiplicity mistakes.
    Channels and valid video frames are independent spatial planes. DC is
    retained and separately reported. Radius 1 is the axial Nyquist; corners
    extend to sqrt(2). No window or mean subtraction is applied.
    """
    if original.shape != recovered.shape or original.ndim != 3:
        raise ValueError("Expected matching [planes, H, W] arrays")
    h, w = original.shape[-2:]
    radius = np.hypot(
        np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    ) * 2
    edges = np.linspace(0, np.sqrt(2) + 1e-6, bins + 1)
    index = np.minimum(np.searchsorted(edges, radius, side="right") - 1, bins - 1)
    counts = np.bincount(index.ravel(), minlength=bins)
    f0 = np.fft.fft2(original, axes=(-2, -1), norm="ortho")
    f1 = np.fft.fft2(recovered, axes=(-2, -1), norm="ortho")
    magnitude = np.abs(np.abs(f1) - np.abs(f0)).mean(axis=0)
    power = (np.abs(f1 - f0) ** 2).mean(axis=0)

    def radial_sum(values):
        return np.bincount(index.ravel(), weights=values.ravel(), minlength=bins)

    energy = radial_sum(power)
    total = energy.sum()
    return dict(
        radius=(edges[:-1] + edges[1:]) / 2,
        magnitude=np.divide(radial_sum(magnitude), counts,
                            out=np.full(bins, np.nan), where=counts > 0),
        mode_fraction=counts.cumsum() / counts.sum(),
        energy_fraction=energy.cumsum() / total if total else np.full(bins, np.nan),
        dc_fraction=float(power[0, 0] / total) if total else 0.0,
    )


def load_planes(path, max_planes, rng):
    """Honor whole-frame masks; reject partial spatial masks (FFT artifacts)."""
    item = torch.load(path, map_location="cpu", weights_only=True)
    original, recovered = (item[key].float().numpy() for key in ("original", "recovered"))
    if original.shape != recovered.shape or original.ndim != 5:
        raise ValueError(f"{path}: expected matching [B, C, T, H, W] tensors")
    mask = np.broadcast_to(item["mask"].numpy(), original.shape)
    if not np.isin(mask, [0, 1]).all():
        raise ValueError(f"{path}: expected binary mask")
    whole = mask.all(axis=(-2, -1))
    if np.any(whole != mask.any(axis=(-2, -1))):
        raise ValueError(f"{path}: partial spatial masks are unsupported")
    valid = np.flatnonzero(whole.ravel())
    if not len(valid):
        raise ValueError(f"{path}: no valid planes")
    if max_planes and len(valid) > max_planes:
        valid = rng.choice(valid, max_planes, replace=False)
    shape = (-1, *original.shape[-2:])
    original, recovered = original.reshape(shape)[valid], recovered.reshape(shape)[valid]
    if not (np.isfinite(original).all() and np.isfinite(recovered).all()):
        raise ValueError(f"{path}: nonfinite selected noise")
    return original, recovered


def plot_noise_comparison(dataset, output, max_pairs=512, max_planes=16,
                          bins=32, seed=1234):
    """Stream sampled eligible pairs on CPU and save PNG, PDF, NPZ and JSON.

    Pair averages have equal weight; curves have no independence/CI claim.
    max_pairs=0 and max_planes=0 use all eligible pairs and all valid planes.
    Missing tensors and malformed data fail explicitly rather than being dropped.
    """
    if max_pairs < 0 or max_planes < 0 or bins < 2:
        raise ValueError("Counts must be nonnegative and bins >= 2")
    dataset, output = Path(dataset).expanduser().resolve(), Path(output).expanduser()
    rng = np.random.default_rng(seed)
    rows = []
    excluded = 0
    for path in sorted(dataset.glob("pairs/*/record.json")):
        row = json.loads(path.read_text())
        if row.get("status") != "completed" or row.get("fallback"):
            excluded += 1
            continue
        rows.append((path, row))
    if not rows:
        raise ValueError(f"No completed, non-fallback pairs in {dataset}")
    eligible = len(rows)
    if max_pairs and len(rows) > max_pairs:
        rows = [rows[i] for i in sorted(rng.choice(len(rows), max_pairs, replace=False))]
    # Fixed bins keep memory constant and make the independent Gaussian control
    # comparable across pairs. Overflow is reported, not silently renormalized.
    hist_edges = np.linspace(0, 6, 121)
    hist = np.zeros((2, len(hist_edges) - 1))
    overflow = np.zeros(2)
    magnitudes, energies, dcs, selected = [], [], [], []
    started = time.monotonic()
    for i, (record_path, row) in enumerate(rows):
        # Local chunk path survives copying a dataset from another machine.
        local = sorted((record_path.parent / "pairs").glob("chunk_*.pt"))
        if len(local) > 1:
            raise ValueError(f"Ambiguous pair tensors: {record_path.parent}")
        path = local[0] if local else Path(row["pair"])
        if not path.is_absolute():
            path = dataset / path
        original, recovered = load_planes(path, max_planes, rng)
        delta = np.abs(recovered - original)
        # Difference of two independent N(0,1) variables is N(0,2).
        random_delta = np.abs(rng.normal(0, np.sqrt(2), size=delta.shape))
        for j, values in enumerate((delta, random_delta)):
            hist[j] += np.histogram(values, hist_edges)[0] / values.size
            overflow[j] += np.mean(values > hist_edges[-1])
        stats = spatial_statistics(original, recovered, bins)
        if magnitudes and not np.array_equal(stats["mode_fraction"], previous_modes):
            raise ValueError("Mixed spatial resolutions: analyze each resolution separately")
        previous_modes = stats["mode_fraction"]
        magnitudes.append(stats["magnitude"])
        energies.append(stats["energy_fraction"])
        dcs.append(stats["dc_fraction"])
        selected.append(str(record_path.relative_to(dataset)))
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(rows)} pairs", flush=True)
    # Empty radial bins stay NaN, without np.nanmean's empty-slice warning.
    values = np.asarray(magnitudes)
    count = np.isfinite(values).sum(axis=0)
    magnitude = np.divide(np.nansum(values, axis=0), count,
                          out=np.full(bins, np.nan), where=count > 0)
    nonzero = np.isfinite(energies).any(axis=1)
    energy = np.asarray(energies)[nonzero].mean(axis=0) if nonzero.any() else np.full(bins, np.nan)
    output.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
        for j, label in enumerate(("Original → inverted", "Independent Gaussian")):
            axes[0].stairs(hist[j] / len(rows) / np.diff(hist_edges), hist_edges,
                           label=label, linewidth=1.8)
        axes[0].set(xlabel="Absolute noise difference", ylabel="Probability density",
                    title="(a) Noise-space difference")
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].plot(stats["radius"], magnitude, color="#c76b32", linewidth=2,
                     marker=".", markersize=4)
        axes[1].set(xlabel="Spatial frequency / axial Nyquist",
                    ylabel=r"Mean $||\mathcal{F}(z^*)|-|\mathcal{F}(z)||$",
                    title="(b) Fourier-magnitude difference")
        axes[2].plot(np.r_[0, stats["mode_fraction"]], np.r_[0, energy],
                     label="Correction", linewidth=2, color="#346aab")
        axes[2].plot([0, 1], [0, 1], "--", color="0.5", label="Flat-spectrum reference")
        axes[2].set(xlabel="Fraction of spatial modes (low → high)",
                    ylabel="Cumulative correction energy", xlim=(0, 1), ylim=(0, 1),
                    title="(c) Energy in low frequencies")
        axes[2].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Original vs inverted noise · {len(rows):,} pairs · spatial FFT")
        for suffix in (".png", ".pdf"):
            fig.savefig(output.with_suffix(suffix), dpi=200)
        plt.close(fig)
    np.savez_compressed(output.with_suffix(".npz"), hist_edges=hist_edges,
                        histogram_density=hist / len(rows) / np.diff(hist_edges),
                        radius=stats["radius"], magnitude=magnitude,
                        mode_fraction=stats["mode_fraction"], energy_fraction=energy,
                        per_pair_magnitude=magnitudes, per_pair_energy=energies)
    metadata = dict(dataset=str(dataset), eligible_pairs=eligible, excluded_records=excluded,
                    sampled_pairs=len(rows), max_planes=max_planes, bins=bins, seed=seed,
                    mean_dc_energy_fraction=float(np.mean(dcs)),
                    zero_correction_pairs=int((~nonzero).sum()),
                    histogram_overflow_fraction=(overflow / len(rows)).tolist(),
                    seconds=round(time.monotonic() - started, 2), records=selected,
                    scope="Spatial latent frequencies; equal pair weighting; no confidence intervals")
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {output}.{{png,pdf,npz,json}} in {metadata['seconds']}s")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/plots/noise_spectrum"))
    parser.add_argument("--max-pairs", type=int, default=512, help="0 = all eligible pairs")
    parser.add_argument("--max-planes", type=int, default=16, help="Random valid channel/frame planes per pair; 0 = all")
    parser.add_argument("--bins", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    plot_noise_comparison(args.dataset, args.output, args.max_pairs,
                          args.max_planes, args.bins, args.seed)


if __name__ == "__main__":
    main()
