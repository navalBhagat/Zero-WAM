# LoRA noise refiner

`zerowam-lora` is an optional third branch alongside `zerowam44m` and
`zerowam200m`. It uses the existing collected noise pairs, grouped splits,
masked noise MSE, validation checkpoint selection and resumable trainer.
Collection does not change and no patch-embedding export is needed.

```mermaid
flowchart TD
    N[Gaussian noise chunk] --> P[Frozen Zero-WAM 2×2 patch embedding]
    D[Human video latents] --> P
    R[Observed robot history] --> P
    A[Past actions] --> AE[Frozen action embedding]
    P --> T[Pretrained Zero-WAM transformer blocks\nvideo attention + trainable LoRA]
    AE --> T
    T --> H[Trainable noise output head]
    H --> S[Original noise + predicted correction]
    S --> Z[Frozen Zero-WAM sampler\nLoRA disabled, no ICL]
```

For the standard width-3072, 30-block checkpoint, rank 16 adds LoRA to the
video self-attention Q/K/V/output projections: **11,796,480 parameters**.
The new 3072 → 192 output head adds **590,016**, giving **12,386,496 trainable
parameters**. The full frozen backbone remains in memory. Width, head count and
block count come from that checkpoint; the standalone ViT width/layer/head flags
do not configure this branch. No learned 3072 → 512/1024 reduction is used.

All original weights, including patch, text and action embeddings, action
attention, cross-attention and feedforward layers, stay frozen. LoRA starts with
zero output weights; the residual head is also zero-initialized, so an untrained
refiner returns its original noise. Gradients reach LoRA after the head starts
learning. Rank and alpha default to 16, with scaling `alpha / rank`.

The refiner reads the human video and observed video/action history. It uses
the bundled empty-text embedding, with no caption or prompt input. The ICL
teacher still uses its cached human caption when collecting inversion targets.
No future observations or teacher KV caches enter the refiner. At chunk zero,
the initial observed frame replaces the first query frame internally and its
noise correction stays zero, matching the existing loss mask.

The native ICL training attention mask makes human tokens available to video
tokens and limits history by time. This branch keeps all context tokens;
the standalone ViTs pool their contexts. This is therefore a comparison of
pretrained model reuse and context processing, rather than only parameter count.
It is a LoRA noise-regression baseline, not a reproduction of NoiseRefine's
output-supervised training objective.

## First DAS6 run

After collection completes, sync the code and run:

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "$ZERO_WAM_ROOT"
module load prun

DATASET="$ZERO_WAM_ROOT/data/noiseicl_seen10_s10"
MODEL="$ZERO_WAM_ROOT/checkpoints/zero-wam-posttrain-robotwin"

python experiments/scripts/noiseicl.py quality --directory "$DATASET"

python experiments/scripts/noiseicl.py plan \
  --stage 5 --training-only --cluster das6 \
  --dataset "$DATASET" \
  --directory experiments/stages/10_overfit_lora \
  --adapter-preset zerowam-lora --lora-backbone "$MODEL" \
  --lora-rank 16 --lora-alpha 16 \
  --overfit-pairs 16 --train-steps 10 --batch 1 \
  --learning-rate 1e-4 --weight-decay 0.01 --validate-every 5 --hours 3

python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/10_overfit_lora --limit 1
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/10_overfit_lora
```

Set `MODEL` to the actual local checkpoint. Planning prints a message before
hashing the config and safetensors files; this can take time for the full model.
The short overfit run opens only training tensors and measures feasibility,
not validation/test performance. Check elapsed time and GPU memory before
choosing a longer run. Gradient checkpointing is enabled by default to reduce
activation memory; `--no-gradient-checkpointing` disables it.

After that pilot passes, plan a fresh full run by removing `--overfit-pairs`,
using a new directory and setting the desired step count/effective batch.
Match training settings to the ViT comparison if that is the intended experiment.
An eight-hour ceiling is not a measured runtime for this larger frozen backbone.

## Checkpoints and inference

`adapter.pt` stores LoRA, the output head, the empty-text embedding and the pinned
backbone identity. `latest.pt` also stores optimizer/RNG/resume state. Neither
duplicates the frozen model weights. Loading requires the same local backbone
files; changing architecture or training settings requires a new campaign.

Existing adapter diagnostics, replay and learned-rollout commands accept this
checkpoint. Offline diagnostics load one frozen backbone. Live inference shares
the server's backbone, temporarily activates LoRA for refinement, then restores
the student's attention masks and disables LoRA before sampling. The stateless
refiner neither reads nor writes the student's KV caches.

CPU tests cover frozen weights, gradient flow, checkpoint-only adapter storage,
resume, first-frame masking and state restoration. Native CUDA execution and
full-checkpoint memory use still require the DAS6 pilot. An optional small native
kernel test is available when pytest and the inference dependencies are installed:

```bash
python -m pytest tests/test_noise_lora.py -q
```
