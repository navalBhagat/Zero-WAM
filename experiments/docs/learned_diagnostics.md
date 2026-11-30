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
