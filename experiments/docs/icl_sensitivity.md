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

Each case runs four full video denoisings: ICL, identical ICL repeat, ICL with
`z + delta`, and ICL with `z - delta`. Every branch rebuilds the same ICL/cache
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
  --tasks beat_block_hammer --contexts-per-task 1 --seeds-per-context 1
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
  --contexts-per-task 3 --seeds-per-context 3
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

## Outputs

- `analysis.json`: actual completed/planned pairs, calibration, per-task and
  equal-task video latent MSE for each perturbation sign.
- `sensitivity_pairs.csv`: paired input-noise MSE and output-video latent MSE.
- `sensitivity_tasks.csv`: seed-averaged, then history-averaged task results.
- `replay/ID/record.json`: baseline-repeat MSE, per-frame future video MSE,
  perturbation seed, and input perturbation size. Observed frame entries are null.
- `replay/ID/videos.pt`: baseline, repeat, plus and minus video latents.
- `replay/ID/comparison.mp4` and `.png`: baseline/plus/minus previews for one
  saved seed per selected history.

Higher video MSE means greater sensitivity, not necessarily worse task behavior.
Plus/minus branches and noise seeds share histories and are not independent
scene trials. Keep this exploratory validation diagnostic separate from test
evaluation and live success results.
