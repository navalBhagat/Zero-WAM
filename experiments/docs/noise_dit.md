# Conditional noise flow DiT

`--architecture dit` adds a separately trained model alongside `vit` and `mlp`.
It uses the same paired dataset, grouped splits and demo/history/action inputs.
No frozen policy is required in the training graph. Existing ViT checkpoints
and training objectives are unchanged.

For each sampled pair, independently draw a continuous `t ~ Uniform(0, 1)`:

```
x_t = (1 - t) * recovered_noise + t * original_noise
velocity_target = original_noise - recovered_noise
loss = masked_mean((velocity(x_t, t, context) - velocity_target)**2)
```

A fresh t is drawn on every visit; there is no fixed grid for training and no
extra Gaussian perturbation. These are paired straight paths, not independently
shuffled endpoint couplings. Additional timesteps do not create independent
robot histories. The original-noise endpoint is Gaussian; the corrected endpoint
need not be Gaussian. Observed/invalid positions retain original noise on the
training path and are excluded from loss.

The DiT has spatial 2x2 noise patches, shared bounded visual context tokenization,
action temporal positions, sinusoidal time embeddings, chunk embeddings,
self-attention, context cross-attention, SwiGLU, and zero-initialized adaptive
LayerNorm gates. A zero velocity head initially gives identity transport.
The 512-wide, 8-block, 8-head model has **62,191,808 parameters**, not 20M.
Cross-attention and per-block adaptive modulation contribute to this count.
With 20K pairs, compare grouped validation performance carefully for overfitting.

Inference uses 5 uniform Euler steps from t=1 down to t=0, caching context tokens
within the solve. Each update is `x += (-1/5) * velocity(x, t, context)`.
The observed first frame is held unchanged for chunk zero. The result feeds the
existing frozen policy sampler; its action noise remains unchanged.
`flow_steps` is stored in the adapter configuration/checkpoint (default 5).
Validation/best-checkpoint selection uses endpoint MSE after the full solve,
not random-time velocity loss. The legacy `train_mse` log field represents
velocity MSE for DiT; validation `mse` remains corrected-noise endpoint MSE.

## DAS6

Finish active collection campaigns before changing their source snapshot.
After committing locally and syncing with git on DAS6:

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "$ZERO_WAM_ROOT"
git pull --ff-only
module load prun

# Replace with your completed dataset directory.
DATASET="$ZERO_WAM_ROOT/data/noiseicl_seen10_s10"
python experiments/scripts/noiseicl.py quality --directory "$DATASET"

# First verify learning and resource use on a small training subset.
python experiments/scripts/noiseicl.py plan \
  --stage 5 --training-only --cluster das6 \
  --dataset "$DATASET" --directory experiments/stages/dit512_overfit \
  --architecture dit --width 512 --layers 8 --heads 8 \
  --overfit-pairs 100 --train-steps 500 --batch 8 \
  --learning-rate 1e-4 --weight-decay 0.01 --validate-every 100 --hours 3
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/dit512_overfit --limit 1

# Full run; use a fresh output directory for changed training settings.
python experiments/scripts/noiseicl.py plan \
  --stage 5 --training-only --cluster das6 \
  --dataset "$DATASET" --directory experiments/stages/dit512_train \
  --architecture dit --width 512 --layers 8 --heads 8 \
  --train-steps 10000 --batch 8 \
  --learning-rate 1e-4 --weight-decay 0.01 --validate-every 500 --hours 3
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/dit512_train --limit 1
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/dit512_train
```

`--batch` is effective batch via sequential gradient accumulation, not simultaneous
GPU batching. At 20K pairs, 10K steps at batch 8 gives about four average passes.
Walltime is an initial budget, not a runtime estimate; full endpoint validation
costs 5 model evaluations per pair. Check the overfit job timing before submitting
the full run. There is no pretrained embedding requirement for this architecture.

For an unchanged dataset already audited, add `--skip-dataset-audit` to a
stage-5 `--training-only` plan. This skips the full planning-time pair audit;
collection manifest/completion checks and training partition checks still run.
The choice is recorded in campaign settings. Omit the flag to audit normally.
