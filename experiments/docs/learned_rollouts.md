# Learned NoiseICL: live development pilot

This experiment tests robot task success, rather than matching saved future
videos. It uses the existing checkpoint without retraining. The four methods
are ICL, Gaussian without ICL/text, oracle inversion at every chunk, and learned
NoiseICL with a fixed quarter-strength correction. The ICL teacher retains cached
human captions and an empty target prompt, matching the original Zero-WAM setup.
The learned backbone receives no ICL or text; the adapter receives the human demo.

## Plan on the cluster

Sync the updated code first. Activate the existing Zero-WAM environment, set
`ZERO_WAM_ROOT` and `ROBOTWIN_ROOT`, and ensure the Robotwin environment and simulator
assets are installed. On DAS6, also load `prun` and follow the GPU usage window.
For Snellius, select `--cluster snellius` instead of `das6` below.

```bash
conda activate zerowam
cd "$ZERO_WAM_ROOT"
python experiments/scripts/noiseicl.py rollouts \
  --dataset experiments/stages/04_collect_pilot_stratified \
  --checkpoint experiments/stages/05_baseline_stratified/jobs/train/adapter.pt \
  --directory experiments/stages/08_seen_rollouts \
  --cluster das6 --scenes 5 --scene-start 200000 \
  --seed 1234 --scale 0.25 --hours 3
```

This plans 25 jobs (five scenes for each dataset task), each containing four
matched episodes: 100 episodes total. It freezes the checkpoint, validation-demo
files and dataset-manifest hashes. Demos are selected deterministically from the
validation split, cycling through the sorted pool; all four methods use the same
demo, simulator scene, instruction and episode noise seed within a job. No training
job is created. Do not edit code or inputs after planning.

Fresh requested simulator seeds do not prove separation from recorded HumanGen
scenes, whose original simulator seeds are unavailable. This is a development
pilot. Known dataset seeds, when present, are excluded from requested/replacement
scenes. Feasibility search records replacement seeds and shares accepted scenes
across methods; errors do not silently select a different scene.

## Run one matched scene first

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/08_seen_rollouts --limit 1
# After the job finishes:
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/08_seen_rollouts
```

Check `jobs/TASK_SCENE/diagnostics/{client.log,server.log}` and the method logs
under `trials/`. Three hours is a configurable ceiling, not a measured runtime;
oracle inversion makes this slower than the saved-history strength sweep.
Incomplete jobs remain visible. Inspect their logs before retrying with
`submit --retry --limit 1`; completed method episodes are retained.

After the first job passes compatibility and runtime checks, submit the other
24 jobs within the cluster's usage rules:

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/08_seen_rollouts --limit 24 --max-concurrent 2
# After completion:
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/08_seen_rollouts --plots
```

`success.csv` reports planned and completed matched scenes, successes, failures
relative to Gaussian (rescues/regressions), fallback episodes and mean per-episode
chunk time. Chunk timing includes cache work and diagnostic persistence, not just
network forward time. `trials.csv` preserves individual outcomes; `timing.csv`
records GPU allocation time. Small-sample uncertainty estimates are descriptive.
All methods must complete a scene before it enters the matched success comparison.
A completed unsuccessful episode is a valid failure, not an incomplete job.

Learned inference uses a fresh noise draw and current observed history at every
chunk. The correction scale is applied only to video noise; action sampling is
unchanged. There is no teacher call or inversion in the learned deployment path.
The oracle is an expensive reference, not a deployable method.

## Copy reports to the laptop

Run locally; replace the login and absolute remote repository path:

```bash
SNELLIUS_LOGIN='YOUR_USERNAME@snellius.surf.nl'
SNELLIUS_REPO='/absolute/path/to/Zero-WAM'
LOCAL_ROLLOUTS="$HOME/projects/Zero-WAM/inspection-results/08_seen_rollouts"
mkdir -p "$LOCAL_ROLLOUTS"
rsync -avh --progress \
  --include='/analysis.json' --include='/success.csv' \
  --include='/trials.csv' --include='/timing.csv' \
  --include='/success.png' --exclude='*' \
  "$SNELLIUS_LOGIN:$SNELLIUS_REPO/experiments/stages/08_seen_rollouts/" \
  "$LOCAL_ROLLOUTS/"
```

Keep the held-out test data and seven unseen tasks out of development choices.
