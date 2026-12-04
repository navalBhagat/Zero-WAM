import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.plots.noise_spectrum import (
    load_planes,
    plot_noise_comparison,
    spatial_statistics,
)


def check_low_frequency_and_phase_correction():
    x = np.cos(2 * np.pi * np.arange(32) / 32)
    low = np.broadcast_to(x, (2, 32, 32)).copy()
    stats = spatial_statistics(np.zeros_like(low), low, bins=32)
    first_tenth = np.searchsorted(stats["mode_fraction"], 0.1)
    assert stats["energy_fraction"][first_tenth] == 1
    assert stats["dc_fraction"] < 1e-12
    # Opposite phases have identical magnitudes, but a nonzero correction.
    phase = spatial_statistics(low, -low)
    assert np.max(phase["magnitude"]) == 0
    assert phase["energy_fraction"][-1] == 1


def check_mask_and_end_to_end(tmp_path):
    root = tmp_path / "dataset"
    pair_dir = root / "pairs" / "example"
    path = pair_dir / "pairs" / "chunk_0000.pt"
    path.parent.mkdir(parents=True)
    original = torch.randn(1, 2, 3, 16, 16)
    recovered = original + 0.1
    original[:, :, 0] = float("nan")  # Invalid frames must not enter the FFT.
    mask = torch.ones_like(original)
    mask[:, :, 0] = 0
    torch.save(dict(original=original, recovered=recovered, mask=mask), path)
    (pair_dir / "record.json").write_text(json.dumps(dict(
        status="completed", pair="/old/machine/pair.pt")))
    a, b = load_planes(path, 0, np.random.default_rng(1))
    assert a.shape == (4, 16, 16)
    assert np.isfinite(a).all()
    metadata = plot_noise_comparison(root, tmp_path / "figure", max_planes=0)
    assert metadata["sampled_pairs"] == 1
    assert abs(metadata["mean_dc_energy_fraction"] - 1) < 1e-10
    for suffix in ("png", "pdf", "npz", "json"):
        assert (tmp_path / f"figure.{suffix}").stat().st_size > 0
    mask[:, :, 1, 0, 0] = 0
    torch.save(dict(original=original, recovered=recovered, mask=mask), path)
    with unittest.TestCase().assertRaisesRegex(ValueError, "partial spatial"):
        load_planes(path, 0, np.random.default_rng(1))


class NoiseSpectrumTest(unittest.TestCase):
    def test_low_frequency_and_phase_correction(self):
        check_low_frequency_and_phase_correction()

    def test_mask_and_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            check_mask_and_end_to_end(Path(directory))
