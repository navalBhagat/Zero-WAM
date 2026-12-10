# ICL noise sensitivity on validation replay

This diagnostic compares fully denoised video latents from ICL with those from
ICL plus an independent perturbation to the starting video noise. Demonstration,
cached text, robot history, solver and original noise remain matched. It uses no
live simulator and does not measure task success.

## Fixed perturbation magnitude

Use the completed 200M validation-strength campaign as the source. Its saved
predictions establish the size, not the direction, of the perturbation:

```text
d = saved learned noise - saved original noise
epsilon = 0.5 * sqrt(equal-task mean correction MSE)
delta = epsilon * independent Gaussian direction normalized to RMS 1
```

Correction MSE is masked to exclude observed frames. Average seeds within each
history, histories within each task, then tasks equally before taking the square
root. Calibration uses every saved replay prediction in the source campaign,
even when replay is restricted to a few tasks. Epsilon is frozen in the manifest.
It matches the RMS of the selected half-strength correction; it is not derived
from video MSE or adapter prediction error against inversion targets.

For a single nonzero size, each case runs four full video denoisings: ICL,
identical ICL repeat, ICL with `z + delta`, and ICL with `z - delta`.
The magnitude sweep reuses the baseline and repeat at every size and runs
plus/minus branches at each nonzero multiplier. Zero is measured using the
repeated baseline. Every branch rebuilds the same ICL/cache
context with cached demo text and guidance scale 5, using the existing teacher
session path. Action sampling is skipped. A separate deterministic CPU random
generator produces delta without advancing the original sampling stream.
The observed first frame is never perturbed. Baseline repeat and observed-frame
checks fail the case if invariance is lost.

## Run on the cluster with the existing validation artifacts

Sync the changed source files first. Plan a one-case smoke campaign:

```bash
python experiments/scripts/noiseicl.py icl-sensitivity \
  --source experiments/stages/16_val_strength/200m \
  --directory experiments/stages/18_icl_sensitivity/smoke \
  --tasks beat_block_hammer --contexts-per-task 1 --seeds-per-context 1 \
  --multipliers 0 1
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/18_icl_sensitivity/smoke --limit 1
```

After the smoke job completes, generate its report with the usual `report`
command. Inspect its `replay/*/comparison.mp4` before planning the larger pilot:

```bash
python experiments/scripts/noiseicl.py icl-sensitivity \
  --source experiments/stages/16_val_strength/200m \
  --directory experiments/stages/18_icl_sensitivity/pilot \
  --tasks beat_block_hammer click_bell grab_roller \
  --contexts-per-task 3 --seeds-per-context 3 --multipliers 0 1
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/18_icl_sensitivity/pilot \
  --limit 3 --max-concurrent 2
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/18_icl_sensitivity/pilot
```

Use task names present in the source; the planner rejects unknown names. Context
selection spans early/later available chunks. Seeds are selected in numeric
order from saved pairs, up to the requested count; actual selected IDs and counts
are frozen in the manifest. No new noise targets or adapter predictions are made.
Do not change source code between planning and execution.

## Magnitude sweep on all ten seen tasks

The existing validation-strength source contains five histories per task and ten
noise seeds per history. Omit `--tasks` and select all of that coverage. The
default multipliers are `0 0.25 0.5 0.75 1 1.5 2`; the command makes them explicit.
The direction and sign pairing remain identical at every size for each case.

```bash
python experiments/scripts/noiseicl.py icl-sensitivity \
  --source experiments/stages/16_val_strength/200m \
  --directory experiments/stages/18_icl_sensitivity/all_seen_sweep \
  --contexts-per-task 5 --seeds-per-context 10 \
  --multipliers 0 0.25 0.5 0.75 1 1.5 2 --hours 3
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/18_icl_sensitivity/all_seen_sweep \
  --limit 10 --max-concurrent 2
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/18_icl_sensitivity/all_seen_sweep
```

This plans 50 history points, 500 replay pairs, and 7,000 full chunk denoisings
across ten task jobs. It retains the same calibration source and perturbation
seed, so the anchor magnitude remains unchanged and overlapping cases use the same
perturbations as the pilot. A fresh campaign recomputes overlapping pilot cases.
It also decodes one comparison preview per history (50 previews), at multiplier 1.
The sweep retains per-frame metrics for every size but saves video latents only
for baseline/repeat and multiplier-1 plus/minus, keeping storage bounded.

Confirm the planner reports 500 pairs before submission. Counts are capped by
source availability: requesting more than five histories or ten seeds cannot
create new cases. These are all 500 saved source replay pairs, not every pair in
the underlying validation split. More histories require a preparation extension using
additional saved validation contexts and predictions. These 50 history points
are not necessarily 50 distinct trajectories or scenes.

Each task now processes 50 pairs rather than nine, with 14 denoisings per pair
rather than four. Estimate walltime from the slowest pilot job, allowing roughly
19.4 times its replay work plus startup and preview costs. Increase `--hours` at
planning time if three hours is too short
for the permitted allocation window. Generate the report again after jobs finish.

## Outputs

- `analysis.json`: completed/planned pairs, calibration, task and equal-task
  video latent MSE at every size.
- `sensitivity_sweep.png` and `.svg`: a single combined plot with one curve per
  task and a dashed equal-task mean. X is delta RMS; Y is video latent MSE relative
  to unperturbed ICL. Signs/seeds are averaged within histories before tasks.
- `sensitivity_pairs.csv`: per-sign/seed/size input-noise and output-video MSE.
- `sensitivity_histories.csv`: sign/seed-averaged history results at each size.
- `sensitivity_tasks.csv`: history-averaged task results at each size.
- `sensitivity_curve.csv`: equal-task mean at each size.
- `replay/ID/record.json`: baseline-repeat MSE, per-frame future video MSE,
  perturbation seed, and `sweep` metrics for every size/sign. Observed frame
  entries are null. The legacy `metrics` field retains multiplier-1 results.
- `replay/ID/videos.pt`: baseline, repeat, plus and minus video latents.
- `replay/ID/comparison.mp4` and `.png`: baseline/plus/minus previews for one
  saved seed per selected history.

Higher video MSE means greater sensitivity, not necessarily worse task behavior.
Plus/minus branches and noise seeds share histories and are not independent
scene trials. Keep this exploratory validation diagnostic separate from test
evaluation and live success results.
