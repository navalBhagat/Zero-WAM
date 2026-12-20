# Recorded-history pilot

For larger configurable collections, use [scaled collection](scaled_collection.md).
This guide retains the five-task pilot and split-repair workflow.

## Prepare and submit

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "$ZERO_WAM_ROOT"
module load prun

python -u experiments/scripts/prepare_noiseicl_pilot.py \
  --humangen-root "$ZERO_WAM_ROOT/data/HumanGen" --cluster das6
cat experiments/stages/04_collect_pilot/pilot.json
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/04_collect_pilot --limit 1
# Check the first job before scaling:
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/04_collect_pilot --limit 80 --max-concurrent 2
```

Defaults: `adjust_bottle`, `beat_block_hammer`, `blocks_ranking_rgb`,
`blocks_ranking_size`, `click_alarmclock`; 20 distinct paired human demos/task,
up to 200 histories/task, two Gaussian seeds/history and at most 25 pairs/job.
Short recordings contribute fewer histories; `pilot.json` records actual counts.
Override the five tasks with `--tasks`. Preparation does not submit jobs.

Collection uses recorded observations and normalized actions in `zerowam`, with
no live simulator. Conversion checks camera/frame alignment and action transforms.
It stores shared frozen-VAE histories once. Reuse an existing conversion via
`--trajectories PATH/trajectories.jsonl` and fresh output/campaign directories.
Keep referenced source histories available.

## Context schema and splits

`noiseicl.py schema` prints the required JSONL fields: `task`, `trajectory_id`,
`scene_id`, `simulator_seed`, `demo_id`, `demo_latent`, `initial`, `history`,
`chunk_count`. Initial files contain `initial_frame`; contiguous
`history/chunk_NNNN.pt` files contain `video` and normalized `actions`.

```bash
python experiments/scripts/noiseicl.py index \
  --trajectories seen_trajectories.jsonl --output experiments/datasets/seen \
  --tasks 5 --trajectories-per-task 20 --points 10
```

Recording/demo groups stay within one split, stratified per task at approximately
70/15/15 by group count; pair counts may differ. At least three independent groups
per task are required. Seven unseen tasks are rejected. HumanGen lacks verified
simulator seeds, so conversion records `null`; live seen-scene evaluation cannot
substitute episode IDs for simulator seeds.

## Repair a historical global split

The original pilot lacked `adjust_bottle` test pairs. For that dataset, create a
new split view without rerunning inversion or copying tensors:

```bash
python experiments/scripts/noiseicl.py resplit \
  --directory experiments/stages/04_collect_pilot \
  --output experiments/stages/04_collect_pilot_stratified --seed 1234
python experiments/scripts/noiseicl.py quality \
  --directory experiments/stages/04_collect_pilot_stratified
```

The new view records provenance and before/after counts in `resplit.json` and
references the original tensors. Keep the original collection available. Use a
fresh training campaign/checkpoint after changing splits; see [training](training.md).
