# Compare pretrained 44M and 200M noise adapters

Both presets reuse the same frozen Zero-WAM patch projection (192 → 3072), then
learn a shared reduction to their internal width. They use the same context
pooling, modality/position information, residual-noise loss and frozen backbone.
They do not require new collection or changed splits.

For the third branch that also reuses pretrained transformer blocks, see
[LoRA refiner](lora_refiner.md). It retains width 3072 and full context tokens,
so that comparison changes both initialization and context processing.

| Preset | Width | Blocks | Heads | SwiGLU hidden width | Total parameters | Trainable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `zerowam44m` | 512 | 8 | 8 | 2048 | 44,309,696 | 43,716,800 |
| `zerowam200m` | 1024 | 9 | 16 | 4352 | 199,986,880 | 199,393,984 |

`baseline` remains the original 42M model with a randomly initialized, trainable
patch projection. Presets fix architecture settings; width/layer/head flags apply
to the baseline only. Pretrained presets require `--patch-embedding`, stage 5 and
`--architecture vit`. Their saved checkpoints include the frozen projection.

## Tunable training settings

Both presets and the original baseline accept:

| Flag | Default | Constraint |
| --- | ---: | --- |
| `--learning-rate` | `0.0001` | Finite and greater than zero |
| `--weight-decay` | `0.01` | Finite and nonnegative; zero is allowed |
| `--validate-every` | `100` | Positive integer optimizer-step interval |

Learning rate is constant; no schedule or warm-up is added. Validation and saving
`latest.pt` occur at the specified interval and always at the final step. A larger
interval reduces evaluation cost but gives coarser best-checkpoint selection and
more training to repeat after interruption. All three values are saved in the
campaign and reported in the training summary. Changing any on resume requires
a fresh run/output directory; optimizer loading will not silently restore a
different learning rate or weight decay. Keep the same settings for the first
model-size comparison.

For example, to validate less frequently, add these flags to the stage-5 plan:

```bash
--learning-rate 1e-4 --weight-decay 0.01 --validate-every 500
```

## After collection finishes

Wait for collecting jobs to finish before syncing executable changes: collection
campaigns check their planned source snapshot. Then activate `zerowam` on DAS6:

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "$ZERO_WAM_ROOT"
module load prun

# Set this to the actual completed central dataset.
DATASET="$ZERO_WAM_ROOT/data/noiseicl_seen10_s10"
EMBEDDING="$ZERO_WAM_ROOT/experiments/datasets/zerowam_patch_embedding.pt"

python experiments/scripts/noiseicl.py quality --directory "$DATASET"
```

Require the quality report to pass and all collection jobs to be complete before
planning training. If the embedding export does not exist yet, create it once:

```bash
if [ ! -f "$EMBEDDING" ]; then
  python experiments/scripts/noiseicl.py export-embedding \
    --model "$ZERO_WAM_ROOT/checkpoints/zero-wam-posttrain-robotwin" \
    --output "$EMBEDDING"
fi
```

## First check a short overfit run

```bash
python experiments/scripts/noiseicl.py plan \
  --stage 5 --training-only --cluster das6 \
  --dataset "$DATASET" \
  --directory experiments/stages/10_overfit_44m \
  --adapter-preset zerowam44m --patch-embedding "$EMBEDDING" \
  --overfit-pairs 100 --train-steps 100 --batch 8 --hours 3
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/10_overfit_44m --limit 1
```

This selects only training pairs; test tensors are not evaluated in overfit mode.
Check the job summary, loss, memory and elapsed time before full training.

## Plan full runs with the same data and training settings

```bash
for preset in zerowam44m zerowam200m; do
  python experiments/scripts/noiseicl.py plan \
    --stage 5 --training-only --cluster das6 \
    --dataset "$DATASET" \
    --directory "experiments/stages/11_train_$preset" \
    --adapter-preset "$preset" --patch-embedding "$EMBEDDING" \
    --seed 1234 --train-steps 5000 --batch 64 \
    --learning-rate 1e-4 --weight-decay 0.01 --validate-every 100 --hours 8
done

# Submit each within your permitted DAS6 allocation/window:
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/11_train_zerowam44m --limit 1
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/11_train_zerowam200m --limit 1
```

Eight hours is a configurable ceiling, not a measured runtime. Validation on the
larger dataset is more expensive than in the original pilot. Training checkpoints
support resuming with the same architecture/settings/code; investigate failures
before `submit --retry`. Do not change executable code after planning.

The shared update count and effective batch match training exposure; they do not
match total compute, since 200M is larger. Checkpoints are selected using validation
MSE. Each full run evaluates its test split after selection; avoid using those
scores for further tuning. Generated-future and live success checks are still
needed before claiming that either adapter improves control.
