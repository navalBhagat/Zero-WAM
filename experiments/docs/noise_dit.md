# Noise flow DiT

`--architecture dit` trains a separate conditional flow alongside the residual
ViTs. Inputs are original video noise, human demo latents, robot history, prior
actions and chunk index. The frozen policy is outside the training graph.

## Objective and inference

For each pair, sample a fresh `t ~ Uniform(0, 1)` on every visit:

```text
x_t = (1 - t) * corrected_noise + t * original_noise
velocity_target = original_noise - corrected_noise
loss = masked_mean((predicted_velocity - velocity_target)**2)
```

`t=1` is original Gaussian noise; `t=0` is corrected noise. Inference uses five
Euler updates `x += (-1/5) * velocity(x, t, context)`. Context tokens are cached
within the solve. The observed first frame is held unchanged on chunk zero;
masked positions are excluded from training loss. Action noise is unchanged.

The 512-wide, 8-block, 8-head model has **62,191,808 parameters**: spatial 2x2
patches, bounded visual context, action positions, sinusoidal time embeddings,
self/cross-attention, SwiGLU and adaptive LayerNorm gates. The zero velocity head
starts at identity transport. `flow_steps` is saved in checkpoints (default 5).

`train_mse` is velocity error; validation `mse` is corrected-noise endpoint error
after five steps. Best-checkpoint selection uses endpoint MSE. Timesteps sampled
from the same pair do not add independent robot histories.

## DAS6

Sync committed code before planning. Do not update executable source during an
active campaign. Set `DATASET` to your completed collection campaign root, not
its `pairs/` subdirectory. Audit a new/changed dataset first; see
[training](training.md) for audit, split and checkpoint behavior.

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "$ZERO_WAM_ROOT"
git pull --ff-only
module load prun
DATASET="/actual/path/to/completed_collection"
```

First run the overfit check. `--skip-dataset-audit` assumes an unchanged, already
audited dataset; omit it otherwise.

```bash
python experiments/scripts/noiseicl.py plan \
  --stage 5 --training-only --cluster das6 --dataset "$DATASET" \
  --directory experiments/stages/dit512_overfit32 \
  --skip-dataset-audit --architecture dit --width 512 --layers 8 --heads 8 \
  --overfit-pairs 32 --train-steps 200 --batch 8 \
  --learning-rate 1e-4 --weight-decay 0 --validate-every 25 --hours 3
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/dit512_overfit32 --limit 1
```

After endpoint MSE improves substantially over the unchanged-noise baseline,
start a fresh full run:

```bash
python experiments/scripts/noiseicl.py plan \
  --stage 5 --training-only --cluster das6 --dataset "$DATASET" \
  --directory experiments/stages/dit512_train \
  --skip-dataset-audit --architecture dit --width 512 --layers 8 --heads 8 \
  --train-steps 5000 --batch 8 \
  --learning-rate 1e-4 --weight-decay 0 --validate-every 500 --hours 6
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/dit512_train --limit 1
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/dit512_train
```

These are pilot settings, not tuned hyperparameters. Choose a walltime permitted
by your cluster allocation. Full validation costs five model evaluations per
pair, so extrapolating only the 32-pair overfit timing underestimates that cost.

## Matched test replay after validation

To compare Gaussian, validation-selected half strength, the direct endpoint and
oracle on identical saved test cases:

```bash
python experiments/scripts/noiseicl.py diagnose \
  --dataset "$DATASET" \
  --checkpoint experiments/stages/dit512_full_10k/jobs/train/adapter.pt \
  --directory experiments/stages/24_dit_test_replay \
  --split test --replay-scales 0 0.5 1 \
  --seed 7654321 --contexts-per-task 5 --repeats 3 --previews-per-task 1 \
  --cluster das6 --hours 3
```

Submit the adapter job first (`submit --limit 1`), then submit the per-task replay
jobs after it completes. `report` writes `replay_tasks.csv` and `analysis.json`;
method `scale_0.5` is half strength and `learned` is full strength. All four
conditions share history, teacher target and video/action noise. Oracle
compatibility checks remain enabled. Frozen replay scales are evaluation
conditions, not a test-set tuning sweep. Keep live strength validation-selected.
