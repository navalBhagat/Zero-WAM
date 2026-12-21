Noise comparison inspired by [Figure 3 of A Noise is Worth Diffusion Guidance](https://arxiv.org/html/2412.03895v1).

From the repository root, using an environment with PyTorch, NumPy and Matplotlib:

```bash
DATASET="$ZERO_WAM_ROOT/data/noiseicl_seen10_s10"
python -m experiments.plots.noise_spectrum --dataset "$DATASET"
```

Defaults sample 512 completed, non-fallback pairs and 16 valid channel/frame
planes per pair, reproducibly. Only CPU tensors are loaded; no models, contexts,
GPU, or simulator are needed. Pair files also contain other tensors, so disk I/O
may dominate. A full pass over all pairs and planes is:

```bash
python -m experiments.plots.noise_spectrum --dataset "$DATASET" \
  --max-pairs 0 --max-planes 0 --output outputs/plots/noise_spectrum_full
```

Outputs are PNG/PDF, NPZ numerical curves (including per-pair curves), and JSON
with sampled record IDs, settings, timing, histogram overflow and DC energy.
The local `pairs/PAIR_ID/pairs/chunk_NNNN.pt` location takes precedence over saved
absolute paths, allowing copied datasets. Record status and fallback are checked;
teacher task success is not a filter.

Panels (a) and (b) compare absolute noise differences and radial means of absolute
Fourier-magnitude differences. The Gaussian control in (a) is sampled from the
exact difference distribution, N(0,2). Panel (c) measures cumulative energy of
the complex Fourier correction, including phase changes, against cumulative mode
count. The dashed diagonal is the flat-spectrum reference. Curves average pairs
equally; they are descriptive and have no independence or confidence-interval claim.

FFTs are spatial only, independently per valid latent channel/frame, orthonormal,
unwindowed, with no mean subtraction. Whole invalid planes (including clamped
frames flagged by the saved mask) are excluded. Partial spatial masks are rejected.
DC is included and its energy fraction reported separately. Frequency radius is
in units of axial Nyquist; corner modes extend to sqrt(2). Empty radial bins are
gaps. This measures latent spatial structure, not temporal frequency or behavioral
importance. Mixed spatial resolutions are rejected; analyze them separately.

## Replay and live evaluation

`noiseicl.py report --directory CAMPAIGN --plots` generates CPU figures without
rerunning inference:

- Diagnostic/test replay: `replay_comparison.png` (equal-task video MSE and
  Gaussian-relative reduction), `replay_tasks.png` (per-task reductions).
- Seen/unseen rollouts: `success.png` (per-task matched success) and
  `success_summary.png` (equal-task success, completion counts and paired
  rescues/regressions against Gaussian).

Incomplete live combinations are excluded from success denominators. These are
descriptive plots; repeated noise seeds do not constitute independent scenes.
`learned` in replay reports is full strength; `scale_0.5` is half strength.
