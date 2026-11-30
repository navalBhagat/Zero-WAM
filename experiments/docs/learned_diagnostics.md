# Validate the learned noise predictor

Use the completed stratified dataset and its best full-training checkpoint.
These diagnostics use validation recordings only; they do not retrain the adapter,
read test tensors, or launch a live simulator. The backbone remains frozen.

## 1. Plan the diagnostic campaign on DAS6

After syncing the updated code:

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "$ZERO_WAM_ROOT"
python experiments/scripts/noiseicl.py diagnose \
  --dataset experiments/stages/04_collect_pilot_stratified \
  --checkpoint experiments/stages/05_baseline_stratified/jobs/train/adapter.pt \
  --directory experiments/stages/06_diagnostics \
  --cluster das6 --contexts-per-task 5 --repeats 3 --hours 3
```

For the current pilot this plans six GPU jobs: one adapter job over all 278
validation pairs, followed by one backbone-replay job per task. Five contexts per
task and both saved seeds give 50 replay pairs. Selection is deterministic and
covers early/late chunk indices without inspecting errors. Smaller datasets use
all available contexts; nothing is repeated to fill the requested sample.

The manifest freezes case selection, demo swaps, checkpoint hash, input hashes,
and the source snapshot. Use fresh directories for a new checkpoint or settings.
Do not change source code after planning. Three hours is a job ceiling, not a
measured runtime; use the first replay job to measure cost before scaling up.

## 2. Run per-task accuracy and demo swaps

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/06_diagnostics --limit 1
```

This first job loads only the adapter. For every validation pair it predicts noise
with the correct demo, a different demo from the same task, and a demo from another
task. Three deterministic swap draws are used by default. Swaps use validation
human demos only and are fixed across both seeds for a history. Small demo pools
can repeat the same alternative: draws are averaged per pair, not treated as new
independent examples. Robot history, original noise, target, and checkpoint stay
fixed. No raw human or robot videos are needed.

After completion:

```bash
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/06_diagnostics
```

Read `noise_tasks.csv` for each task/condition's noise MSE, unchanged-noise baseline,
percentage reduction, and increase relative to the correct demo. `analysis.json`
also reports an average giving each task equal weight. `noise_pairs.csv` contains
individual predictions' scores. The correct-demo validation mean should agree
with the baseline training summary up to numerical differences.

Wrong-task demos worsening predictions supports use of task information. Small
same-task differences may be reasonable when demos describe equivalent goals.
Noise-MSE improvement alone does not establish improved generated video or robot
success. These diagnostics do not provide statistical confidence intervals;
contexts sharing a demo/recording are correlated, as are the two seeds per context.

## 3. Check frozen-model future predictions

Submit one replay task as a pilot, after the adapter job succeeds:

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/06_diagnostics --limit 1
```

Each pair compares four unconditioned video predictions with its stored teacher:

- `gaussian`: the original saved noise;
- `oracle`: the saved inversion noise;
- `learned`: noise predicted using the correct human demo;
- `wrong_demo`: noise predicted using the first wrong-task demo swap.

Adapter predictions are saved by the first job, so the replay server need not
keep both networks on GPU. Every method rebuilds the same recorded observation/
action history without ICL or text. Saved action noise and sampler settings are
held fixed. This runs video generation only, not action execution or new inversion.
The target is the original cached teacher prediction, retaining the conditioning
used when that dataset was collected.

Oracle replay runs first. Its relative reconstruction error must agree with the
stored collection error within `1e-4 + 0.02 * abs(stored_error)`. A mismatch fails
the job before running the other methods: inspect backbone weights, precision,
sampler, and histories before drawing conclusions. The server checks recorded
backbone path, solver-step count, dtype, and FP32 video state; old collection
records do not contain a cryptographic hash of the backbone weights themselves.
The oracle check is therefore an important numerical compatibility test.

After the pilot, review its report, logs, and preview:

```bash
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/06_diagnostics
```

`replay_tasks.csv` reports video-latent MSE and relative reconstruction error per
task/method, improvement over Gaussian noise, and the fraction of sampled pairs
that improve. `analysis.json` includes task-balanced averages and job progress.
Expect oracle replay to reproduce the collection result; the key learned-model
question is whether `learned` improves on `gaussian` under the same history.

By default one context/seed per task has a labelled `comparison.mp4` and PNG under
`replay/PAIR_ID/`. Columns are teacher, Gaussian, oracle, learned, and wrong-demo;
rows are head, left-wrist, and right-wrist cameras. Previews decode standalone
short latent chunks, not full trajectories; temporal decoder context is not
reconstructed. Numerical metrics are measured on the original latent tensors,
excluding the clamped initial frame, before any decoding. Preview VAE work uses
the existing transformer offload/cache checks. Use `--previews-per-task 0` at
planning time to omit decoding, or increase it for more fixed examples.

If the pilot is compatible, submit the four remaining replay tasks, at most two
running concurrently, within your permitted DAS6 GPU window:

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/06_diagnostics --limit 4 --max-concurrent 2
```

Completed jobs/pairs are skipped. Retry an inactive incomplete job with
`submit --retry --limit 1`; completed adapter cases and replay pairs are reused.
A changed checkpoint, case input, or prediction artifact is rejected. Resolve a
failed dependency before submitting its replay jobs. Collection data and the
trained checkpoint are never overwritten.

## Code and outputs

Reusable input loading, swap evaluation, replay, and preview decoding live in
`wan_va/noise_inversion/`. Experiment code plans jobs, handles RPCs, and writes CSVs.
The existing `OnlineSession` builds frozen history caches for both collection and
replay. The trainer and adapter diagnostics share one example loader.

```text
06_diagnostics/
  manifest.json, source.zip
  jobs/adapter_diagnostics/{results.json,summary.json,cases/PAIR_ID/}
  jobs/replay_TASK/{summary.json,diagnostics/}
  replay/PAIR_ID/{record.json,videos.pt,comparison.mp4,comparison.png}
  analysis.json, noise_tasks.csv, noise_pairs.csv, replay_tasks.csv
```

The cached adapter predictions and future tensors support inspection/resumption.
No robot-success claim should be inferred from these recorded-history checks;
closed-loop RoboTwin evaluation is a later experiment requiring scene setup.

## Inspect completed replay failures

After syncing the updated code, run this where the original campaign and its
input files still exist (CPU only):

```bash
cd "$ZERO_WAM_ROOT"
python experiments/scripts/noiseicl.py inspect-replay \
  --directory experiments/stages/06_diagnostics --bundle
```

`inspection/contexts.csv` averages the two seeds for each history. `stages.csv`
compares initial and later histories within each task. `pairs.csv` adds correction
size relative to the oracle and their directional agreement (cosine). The worst
contexts are ranked by excess video MSE over Gaussian; all cases remain included.
These checks distinguish widespread harm from a few large failures and help test
whether predicted corrections are too large or point in the wrong direction.
They describe correlated cases, rather than independent trials.

`inspection/previews.md` links the existing fixed previews. These examples were
chosen before scoring and are not necessarily the worst cases. The bundle
`inspection/replay_review.tar.gz` includes these reports, replay records, and
existing PNG/MP4 previews. It excludes tensor files and model checkpoints.

### Copy from Snellius to your laptop

Run this in a **local terminal**. Replace both placeholders with your actual
Snellius login and the absolute repository path there. Remote environment
variables are deliberately not used in the transfer path.

```bash
SNELLIUS_LOGIN='YOUR_USERNAME@snellius.surf.nl'
SNELLIUS_REPO='/absolute/path/to/Zero-WAM'
LOCAL_REVIEW="$HOME/projects/Zero-WAM/inspection-results/06_diagnostics"
mkdir -p "$LOCAL_REVIEW"
rsync -avh --progress \
  "$SNELLIUS_LOGIN:$SNELLIUS_REPO/experiments/stages/06_diagnostics/inspection/replay_review.tar.gz" \
  "$LOCAL_REVIEW/"
tar -xzf "$LOCAL_REVIEW/replay_review.tar.gz" -C "$LOCAL_REVIEW"
```

Open `inspection/previews.md` inside that local directory to find the previews.
The portable bundle is sufficient for review; running `inspect-replay` again
requires the original tensors and paths on the cluster.

## Test smaller corrections on exactly the same cases

This sweep uses the saved adapter predictions and the same 50 validation pairs.
It does not retrain the adapter. Each GPU job repeats the oracle compatibility
check and the original Gaussian/learned controls, then tests quarter and half
strength. Only correction amplitude changes:

```text
new noise = original noise + strength × predicted correction
strength: 0 (Gaussian), 0.25, 0.5, 1 (learned)
```

Plan a fresh campaign on the cluster where the original inputs are accessible:

```bash
python experiments/scripts/noiseicl.py sweep-strength \
  --source experiments/stages/06_diagnostics \
  --directory experiments/stages/07_strength_sweep \
  --scales 0 0.25 0.5 1 --hours 3
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/07_strength_sweep --limit 1
```

This creates five GPU jobs, one per task, using the source campaign's cluster.
No adapter job or new video decoding is needed. Do not edit code after planning.
Check the pilot with `report`, then submit the remaining jobs within the cluster's
usage rules:

```bash
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/07_strength_sweep
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/07_strength_sweep --limit 4 --max-concurrent 2
# Run again after completion:
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/07_strength_sweep
```

Review `analysis.json`, `strength_tasks.csv`, and `strength_pairs.csv`. Improvement
at smaller strength would support further investigation of correction amplitude;
it would not establish why the full prediction fails or demonstrate robot success.
This is exploratory validation analysis; keep the test set untouched.

Copy the small sweep reports from your local terminal after generating them:

```bash
LOCAL_SWEEP="$HOME/projects/Zero-WAM/inspection-results/07_strength_sweep"
mkdir -p "$LOCAL_SWEEP"
rsync -avh --progress \
  --include='/analysis.json' --include='/strength_tasks.csv' \
  --include='/strength_pairs.csv' --exclude='*' \
  "$SNELLIUS_LOGIN:$SNELLIUS_REPO/experiments/stages/07_strength_sweep/" \
  "$LOCAL_SWEEP/"
```
