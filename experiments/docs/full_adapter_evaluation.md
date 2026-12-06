# Full 44M / 200M evaluation on DAS6

Run from `$ZERO_WAM_ROOT` after syncing the updated source. Planning freezes
source hashes: finish syncing before planning and do not edit source while jobs
are running. No training checkpoints or dataset tensors need to leave DAS6.

## Sync the changed source

Run locally from this repository, replacing the SSH host:

```bash
DAS6_LOGIN='pcurvo@YOUR_DAS6_HOST'
DAS6_REPO='/var/scratch/pcurvo/nbhagat-workspace/src/Zero-WAM'
rsync -avh --relative \
  experiments/noiseicl/cli.py \
  experiments/noiseicl/diagnostics.py \
  experiments/noiseicl/inspection.py \
  experiments/noiseicl/rollouts.py \
  experiments/noiseicl/training_comparison.py \
  wan_va/noise_inversion/diagnostics.py \
  wan_va/noise_inversion/replay.py \
  wan_va/noise_inversion/replay_preview.py \
  experiments/docs/full_adapter_evaluation.md \
  "$DAS6_LOGIN:$DAS6_REPO/"
```

Then use the following commands on DAS6.

## Training MSE plots (CPU)

```bash
python experiments/scripts/noiseicl.py compare-training \
  --campaigns experiments/stages/11_full_compare/44m experiments/stages/11_full_compare/200m \
  --labels 44M 200M --directory experiments/plots/full_compare
```

Outputs: `validation_mse.png`, `test_mse.png`, underlying CSVs and
`training_comparison.json`. Gaussian is the measured `zero_residual_mse` against
the same inversion targets. Validation curves use optimizer steps; test bars use
the validation-selected checkpoint. These are noise errors, not task success.
Matching baseline counts/errors are checked; use runs trained on the same dataset.

## Freeze settings

The commands below use full correction (`scale=1`), matching training MSE and
standard replay. This is a declared setting, not a strength chosen using test
results. If tuning is needed, first run `diagnose --split val` in separate fresh
directories and `sweep-strength` there. Test campaigns cannot be used for sweeps.
Standard replay currently measures full correction; use scale 1 for the matched
live evaluation below.

Recorded replay uses saved collection noise; `--seed` controls selection and demo
swaps only. Live sampling starts a fresh random stream for each matched episode;
its seed is checked against every eligible collected pair seed. This checks seed
identity, not statistical independence. HumanGen's original simulator seeds are
unknown, so separation from its recorded scenes cannot be certified.

## Plan held-out replay and live success

Resolve the existing training dataset path from each manifest; both runs must
point to the same dataset. Use identical seeds and budgets for both adapters.

```bash
DATASET=$(python - <<'PY'
import json
from pathlib import Path
paths = []
for model in ('44m', '200m'):
    manifest = json.loads(Path(f'experiments/stages/11_full_compare/{model}/manifest.json').read_text())
    paths.append(next(job['dataset'] for job in manifest['jobs'] if job['kind'] == 'train'))
assert paths[0] == paths[1], 'Training datasets differ; check before testing'
print(paths[0])
PY
)

for model in 44m 200m; do
  CHECKPOINT="experiments/stages/11_full_compare/$model/jobs/train/adapter.pt"
  python experiments/scripts/noiseicl.py diagnose \
    --dataset "$DATASET" --checkpoint "$CHECKPOINT" \
    --directory "experiments/stages/12_test_replay/$model" \
    --split test --seed 7654321 --contexts-per-task 5 \
    --repeats 3 --previews-per-task 1 --cluster das6 --hours 3

  python experiments/scripts/noiseicl.py rollouts \
    --dataset "$DATASET" --checkpoint "$CHECKPOINT" \
    --directory "experiments/stages/13_test_rollouts/$model" \
    --split test --seed 7654321 --scale 1 \
    --scenes 5 --scene-start 300000 --cluster das6 --hours 3
done
```

Replay measures noise MSE on all eligible test pairs, including correct,
alternative same-task and wrong-task demos (three swaps each). Video replay uses
the selected histories and their saved noise seeds. It compares Gaussian,
inversion oracle, learned correct demo, first same-task swap (`same_demo`), and
first wrong-task swap (`wrong_demo`), all against the original correct-demo ICL
teacher target. Swap errors measure sensitivity to that fixed target; a higher
error alone does not establish that the alternative future is appropriate.
Previews include all five predictions plus the teacher.

Live rollouts measure task success on current observations, with Gaussian
(`control`), ICL, oracle and learned methods matched within each scene. The two
adapters use the same test-demo pool, scene requests and episode noise seed.
Once policies diverge, their observed histories naturally differ. Known recorded
simulator seeds are excluded, including from feasibility replacements.

## Submit and report

First submit one job per campaign and check logs/runtime. Replay first runs the
adapter job; dependent replay jobs are submitted after it completes.

```bash
for model in 44m 200m; do
  for stage in 12_test_replay 13_test_rollouts; do
    python experiments/scripts/noiseicl.py submit \
      --directory "experiments/stages/$stage/$model" --limit 1
  done
done
```

After those jobs complete, submit remaining jobs. Repeat this command after the
adapter job if replay jobs were not ready; completed jobs are skipped. The
concurrency limit applies per campaign, so submit within your total GPU budget.

```bash
for model in 44m 200m; do
  for stage in 12_test_replay 13_test_rollouts; do
    python experiments/scripts/noiseicl.py submit \
      --directory "experiments/stages/$stage/$model" --limit 100 --max-concurrent 2
  done
done
```

After completion:

```bash
for model in 44m 200m; do
  python experiments/scripts/noiseicl.py report \
    --directory "experiments/stages/12_test_replay/$model"
  python experiments/scripts/noiseicl.py report \
    --directory "experiments/stages/13_test_rollouts/$model" --plots
done
```

Compare each adapter's replay `analysis.json` / `replay_tasks.csv`, and live
`success.csv`. Keep the two adapter success reports separate: pooling them would
mix their learned methods. Inspect completion counts before interpreting results.

## Copy only small results to the laptop

Run locally. Set `DAS6_LOGIN` to your SSH alias or reachable DAS6 hostname; the
remote repo path below matches the supplied training summaries. No checkpoints,
latents, videos, pair files or source archives are included.

```bash
DAS6_LOGIN='pcurvo@YOUR_DAS6_HOST'
DAS6_REPO='/var/scratch/pcurvo/nbhagat-workspace/src/Zero-WAM'
mkdir -p inspection-results/full_compare
rsync -avh --prune-empty-dirs \
  --include='/plots/' --include='/plots/full_compare/' \
  --include='/plots/full_compare/***' \
  --include='/stages/' --include='/stages/12_test_replay/' \
  --include='/stages/13_test_rollouts/' \
  --include='/stages/12_test_replay/*/' \
  --include='/stages/13_test_rollouts/*/' \
  --include='analysis.json' --include='noise_tasks.csv' \
  --include='replay_tasks.csv' --include='success.csv' \
  --include='trials.csv' --include='timing.csv' --include='success.png' \
  --exclude='*' \
  "$DAS6_LOGIN:$DAS6_REPO/experiments/" inspection-results/full_compare/
```

## Recover incomplete scenes after the December rollout repair

Wait until all existing campaign jobs have stopped before syncing source. Run
locally from the repository (using the DAS6 variables above):

```bash
rsync -avh --relative \
  evaluation/robotwin/eval_policy_client_openpi.py \
  experiments/runtime/scenes.py \
  experiments/noiseicl/execution.py \
  experiments/noiseicl/recovery.py \
  experiments/noiseicl/cli.py \
  "$DAS6_LOGIN:$DAS6_REPO/"
```

On DAS6, repair provenance before submitting retries:

```bash
for model in 44m 200m; do
  python experiments/scripts/noiseicl.py repair-rollouts \
    --directory "experiments/stages/13_test_rollouts/$model" \
    --hours 4 --episode-timeout 7200
  python experiments/scripts/noiseicl.py submit \
    --directory "experiments/stages/13_test_rollouts/$model" \
    --retry --limit 50 --max-concurrent 2
done
```

The repair command preserves the prior source archive and manifest under
`recovery/`, records changed files, and retains every completed method episode,
including unsuccessful outcomes. It requires inactive jobs, unchanged frozen
inputs, and source changes restricted to the rollout repair files. It does not
submit jobs itself. A repaired campaign contains completed episodes from the
original source and retries under the recorded repaired source.

Each subsequent method reuses a completed method's scene and instruction after
checking the registry and scene slot. It does not run the stochastic expert
feasibility test again; actual scene setup still runs and failures remain errors.
Initial scene selection still requires expert feasibility. The client timeout
is now two hours by default, configurable via repair; Slurm walltime is separate.
Four hours is a starting retry budget, not a guarantee of oracle completion.

After retries finish, regenerate `report --plots` for both campaigns. Check
`success.csv` for five valid matched scenes per task before adding another five.

## Direct validation strength sweep (200M)

This supersedes the separate validation replay followed by a sweep. After syncing
`cli.py`, `diagnostics.py`, `execution.py`, `inspection.py`, `submission.py`, and
`strength.py` under `experiments/noiseicl/`, run on DAS6:

```bash
python experiments/scripts/noiseicl.py validation-strength \
  --training experiments/stages/11_full_compare/200m \
  --directory experiments/stages/16_val_strength/200m \
  --contexts-per-task 5 --seed 7654321 \
  --scales 0 0.25 0.5 1 --hours 3 \
  --submit --max-concurrent 2
```

Use a fresh destination. The command finds the training dataset and selected
checkpoint from the training campaign, freezes validation-only cases, and submits
one adapter job followed by a dependent per-task GPU array. No manual second
submission is needed. It computes noise predictions with one swap of each type
for diagnostics; video generation evaluates only the declared strengths and the
inversion oracle. No previews or separate source replays are generated. Each
case's oracle still checks the saved reconstruction error. The old source-based
`sweep-strength` command remains available for existing completed diagnostics.

If the adapter job fails, its `afterok` array will not run: inspect logs before
retrying and reconcile pending dependency jobs. If any submission fails, retain
the directory and inspect the manifest rather than rerunning the planning command.
After successful completion, run:

```bash
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/16_val_strength/200m
```

Read `completed_pairs` versus `planned_pairs`, then `macro_mse` in `analysis.json`.
Compare `strength_tasks.csv` and `strength_pairs.csv` for per-task and paired
results. Reporting does not automatically make strength plots.
