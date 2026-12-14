# Action sensitivity and matched live ICL perturbations

These two new campaigns answer whether random starting-video-noise perturbations
change actions and preserve successful policy behavior. Neither performs inversion,
loads an adapter, trains a model, or generates new inversion targets. Recorded
analysis reuses original video/action noise saved with earlier collected pairs;
recovered noise and teacher targets in those files are not used.

## Fixed protocol

Both retain human ICL, cached human captions, an empty target prompt, guidance 5,
and the existing solver. Three conditions: unperturbed ICL, ICL + delta, ICL - delta.
Delta RMS is frozen from the completed validation sweep (0.25657709980113974).
Only future video noise is perturbed; observed frames and action-sampling noise
are unchanged. CPU perturbation RNG is independent of video/action sampling.

Ten seen tasks: adjust_bottle, beat_block_hammer, blocks_ranking_rgb,
blocks_ranking_size, click_alarmclock, click_bell, dump_bin_bigbin, grab_roller,
handover_block, handover_mic.

- **Recorded actions:** the same 50 validation histories, first three numeric
  saved seeds/history = 150 cases. Three branches/case = 450 forward evaluations,
  plus one identical baseline repeat per task (10 extra; 460 total).
  Perturbation directions match the original video-sensitivity sweep for those IDs.
  Every branch rebuilds identical recorded history. Active-channel normalized
  action MSE/MAE exclude the unexecuted first-frame actions on initial chunks.
  Gripper midpoint disagreement compares normalized outputs above/below zero;
  it is a diagnostic threshold, not measured success or a simulator gripper rule.
- **Live:** three scene/noise combinations per task: 600000/920001,
  600001/920002, 600002/920003 = 30 matched combinations / 90 episodes.
  Validation-demo paths cycle deterministically through each task's sorted pool.
  All three conditions share demo, accepted scene and instruction. Plus/minus
  use opposite directions keyed by task/requested scene/noise seed/chunk. New
  delta is applied each chunk. Original video/action noise hashes must match
  at shared chunk indices; histories diverge after different actions.
- Planning checks collected sampling-seed overlap and excludes known recorded
  scene seeds from requested and expert-feasibility replacement scenes. Original
  HumanGen simulator seeds are unknown: scene separation cannot be certified.
- Primary live outcome: retained baseline successes / baseline successes.
  Also report overall success, regressions, rescues and paired scene uncertainty.
  Baseline failures remain included. Positive/negative conditions share scenes;
  they are not independent trials. Scene and noise effects are not separately
  identifiable because they vary together. Three scenes/task is preliminary.

## Sync before planning

Wait for jobs using the checkout to finish before changing source. These are new
campaigns: never overwrite the existing sweep or change its digest. Run locally:

```bash
cd /Users/navalbhagat/projects/Zero-WAM
rsync -avR \
  evaluation/robotwin/eval_policy_client_openpi.py \
  evaluation/robotwin/run_metadata.py \
  wan_va/wan_va_server.py \
  wan_va/noise_inversion/online.py \
  wan_va/noise_inversion/policy_sensitivity.py \
  experiments/noiseicl/execution.py \
  experiments/noiseicl/reporting.py \
  experiments/noiseicl/policy_sensitivity.py \
  experiments/scripts/policy_sensitivity.py \
  pcurvo@fs4.das6.science.uva.nl:/var/scratch/pcurvo/nbhagat-workspace/src/Zero-WAM/
```

This assumes the current sensitivity code and existing cluster environment are
already present. It copies no datasets/checkpoints. Finish syncing executable
changes before either plan; planning snapshots the entire executable source.
Do not change source while planned jobs are queued/running.

## Plan on DAS6 (no submissions)

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "$ZERO_WAM_ROOT"

python experiments/scripts/policy_sensitivity.py plan-actions \
  --source experiments/stages/18_icl_sensitivity/all_seen_sweep \
  --directory experiments/stages/21_action_sensitivity --hours 3

python experiments/scripts/policy_sensitivity.py plan-live \
  --source experiments/stages/18_icl_sensitivity/all_seen_sweep \
  --directory experiments/stages/22_policy_sensitivity --hours 3 \
  --episode-timeout 2400
```

Expect 150 action cases / 10 task jobs, and 30 live jobs / 90 episodes.
Each live job runs its three conditions sequentially on one GPU. Three hours is
an allocation ceiling; 2400 seconds is a per-method client timeout. The source
RMS is loaded from the sweep manifest, never tuned using these results.

## Smoke jobs, then the rest

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/21_action_sensitivity --limit 1
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/22_policy_sensitivity --limit 1
```

These submit one task's 15 recorded cases and one live matched combination.
After both jobs leave the queue, require successful summaries before scaling:

```bash
python experiments/scripts/policy_sensitivity.py check-smoke \
  --directory experiments/stages/21_action_sensitivity
python experiments/scripts/policy_sensitivity.py check-smoke \
  --directory experiments/stages/22_policy_sensitivity
```

If either command fails, inspect `jobs/FIRST_JOB/diagnostics/client.log`,
`server.log` and the Slurm output. Being absent from `squeue` does not mean success.
Successful smoke runs remain part of the full campaign. Then submit the rest:

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/21_action_sensitivity \
  --limit 10 --max-concurrent 1
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/22_policy_sensitivity \
  --limit 30 --max-concurrent 2
```

This allows at most **three GPUs total across these two campaigns**. Use lower
concurrency if required by the permitted DAS6 usage window. Existing running
jobs count toward your total separately. Completion before a meeting cannot be
guaranteed: use smoke timings and queue state. If only one campaign can finish,
prioritize live behavior as requested by the supervisor.

After an inactive job errors or times out, inspect logs before retrying with the
same command plus `--retry`. Completed action pairs and live method episodes
are reused. Completed unsuccessful policy episodes are outcomes and never retried
merely because they failed the task. Reports require all three live conditions
before a combination enters the main comparison.

## Report and plot (CPU, including partial results)

```bash
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/21_action_sensitivity --plots
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/22_policy_sensitivity --plots
```

The reports do not submit anything or require a GPU. They read small records;
Matplotlib is needed for plots. Read completion counts before interpreting them:
150/150 action cases; 30/30 live combinations. The action report includes task
means and CSVs, averaging signs/seeds within history before histories/tasks.
The live report includes per-task counts, overall counts, retention, rescues,
regressions and descriptive task-stratified paired scene bootstrap gain intervals.
Retention is null if baseline has zero successes, not zero percent.

Output files:

- Actions: `analysis.json`, `action_pairs.csv`, `action_histories.csv`,
  `action_tasks.csv`, `action_sensitivity.png` / `.svg`.
- Live: `analysis.json`, `trials.csv`, `success.csv`, `overall.csv`,
  `policy_success.png` / `.svg`, `policy_tasks.png` / `.svg`.
- Recorded actions additionally retain `actions/ID/actions.pt` and `record.json`.
  No latent videos are newly saved by this action diagnostic.

## Copy only small reports locally

Run locally after regenerating reports:

```bash
cd /Users/navalbhagat/projects/Zero-WAM
mkdir -p experiments/stages/21_action_sensitivity experiments/stages/22_policy_sensitivity

rsync -av --include='analysis.json' --include='action_*.csv' \
  --include='action_sensitivity.*' --exclude='*' \
  pcurvo@fs4.das6.science.uva.nl:/var/scratch/pcurvo/nbhagat-workspace/src/Zero-WAM/experiments/stages/21_action_sensitivity/ \
  experiments/stages/21_action_sensitivity/

rsync -av --include='analysis.json' --include='trials.csv' \
  --include='success.csv' --include='overall.csv' --include='policy_*.png' \
  --include='policy_*.svg' --exclude='*' \
  pcurvo@fs4.das6.science.uva.nl:/var/scratch/pcurvo/nbhagat-workspace/src/Zero-WAM/experiments/stages/22_policy_sensitivity/ \
  experiments/stages/22_policy_sensitivity/
```

No local checkpoint/tensor copies are needed. Source snapshots and full episode
provenance stay on DAS6. Keep these exploratory validation protocols distinct
from the completed full-strength test replay and half-strength unseen evaluation.
