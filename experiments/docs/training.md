# Adapter training

Use a completed collection campaign root as `--dataset`: it must contain
`manifest.json` with stage `collect` or `benchmark`, plus completed job summaries.
Do not pass its `pairs/` subdirectory or a training campaign.

## Audit once

```bash
python experiments/scripts/noiseicl.py quality --directory "$DATASET"
```

Quality checks cover finite targets, shapes/masks, provenance, duplicate pairs,
and recording/demo split separation. Reports go to `quality/`. `--metadata-only`
skips tensor loading, but imported-pair provenance still hashes tensor files.

Training-only plans audit all pairs by default, even for an overfit subset.
For an unchanged, already audited dataset, add `--skip-dataset-audit`. Manifest,
completion and training partition checks still run; the choice is recorded.

## Overfit, then validate

Start with 32 training pairs, batch 8, 200 steps and validation every 25 steps.
The subset is selected reproducibly. Overfit mode selects checkpoints on that
subset and does not read validation/test tensors. Look for endpoint MSE clearly
below `zero_residual_mse`, the unchanged-noise baseline.

Then create a fresh campaign without `--overfit-pairs`. Full training selects
`adapter.pt` on validation endpoint MSE and evaluates test tensors after selection.
Check held-out performance before interpreting training improvement as progress.
See [DiT commands](noise_dit.md) and [ViT preset commands](adapter_comparison.md).

| Flag | Default | Meaning |
| --- | --- | --- |
| `--train-steps` | 5000 | Optimizer updates; increase if validation still improves |
| `--batch` | 64 | Effective batch via sequential gradient accumulation |
| `--learning-rate` | 1e-4 | Constant AdamW learning rate |
| `--weight-decay` | 0.01 | AdamW weight decay; zero is supported |
| `--validate-every` | 100 | Validation and resumable-state save interval |

Validation/saving also occur at the final step. `latest.pt` restores optimizer
and RNG state. Changed architecture, data or training settings require a fresh
output directory. Expected average dataset passes are `steps * batch / train_pairs`;
pairs are sampled with replacement. Measure GPU time before setting a full-run
walltime; endpoint validation can be expensive, especially for flow adapters.

## Extend a completed training-only run

Create a fresh campaign that preserves `latest.pt` (optimizer/RNG state),
`adapter.pt` (best checkpoint) and the existing training log:

```bash
python experiments/scripts/extend_noise_training.py \
  --directory experiments/stages/dit512_full_pilot \
  --output experiments/stages/dit512_full_10k \
  --additional-steps 5000 --hours 6 --skip-dataset-audit
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/dit512_full_10k --limit 1
```

The extension inherits the original dataset and training hyperparameters. It
records the source checkpoint hash in `continued_from.json`, snapshots current
code, and leaves the original campaign untouched. Only use the audit skip flag
for an unchanged dataset. The training loader still checks resume compatibility.
