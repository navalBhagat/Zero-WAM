# Scaled recorded-history collection

Use `noiseicl.py prepare` for a fresh campaign. It keeps original human/robot
pairings, selects 50 robot trajectory intervals per task in stable ID order,
and samples up to ten distinct histories along each trajectory. Human demos may
be shared across those trajectories; no minimum unique-demo count is imposed.
Short recordings contribute fewer histories; no padding or duplicate points.

Default counts are 50 robot trajectories per task and 50 noise seeds per history.
Ten explicitly selected seen tasks give a ceiling of 250,000 pairs. Choose the
10 task names before running; the command accepts any positive number of seen
tasks so the same path can be benchmarked on a smaller subset. Seven unseen tasks
are rejected. This command does not change model architecture or launch training.

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "$ZERO_WAM_ROOT"
module load prun
# Set this array to your ten selected seen task names:
# Example: retain the original five tasks and add five seen tasks.
TASKS=(adjust_bottle beat_block_hammer blocks_ranking_rgb blocks_ranking_size
       click_alarmclock click_bell dump_bin_bigbin grab_roller handover_block handover_mic)
```


Preparation requires 50 robot trajectories per task, each with its published human
pairing. The current release maps these to 19–20 distinct human demos per task;
50 ICL samples must not be interpreted as 50 distinct human demonstrations. To download every published pairing rather
than only the fixed ~20 reference demos, run the following after defining `TASKS`:

```bash
# First inspect the download size. No video files are selected.
bash setup/zerowam/download.sh dataset --profile seen \
  --tasks "${TASKS[@]}" --all-paired-demos --storage-root "$ZERO_WAM_ROOT/data"
# Then download. Replace 50 with a quota allowance you have checked is available.
bash setup/zerowam/download.sh dataset --profile seen \
  --tasks "${TASKS[@]}" --all-paired-demos --storage-root "$ZERO_WAM_ROOT/data" \
  --download --quota-free-gib 50
```

The resolver uses the pinned revision's ICL pairing configuration, reports actual
available demo counts, and requires their latent files. It does not fabricate
missing demos or infer them from the counts in the paper. These downloads must
finish before preparation. Only the small pairing metadata is fetched during the
size-planning step; the selected dataset payload waits for `--download`.

After the download completes, prepare the collection:

```bash
python experiments/scripts/noiseicl.py prepare \
  --humangen-root "$ZERO_WAM_ROOT/data/HumanGen" \
  --histories experiments/datasets/seen10_histories \
  --tasks "${TASKS[@]}" \
  --trajectories-per-task 50 --points 10 --seeds-per-point 50 \
  --output experiments/datasets/seen10_index \
  --directory experiments/stages/09_collect_seen10 \
  --pairs-per-job 100 --cluster das6 --hours 3
```

Alternatively pass `--trajectories /absolute/path/to/trajectories.jsonl` instead
of `--humangen-root`/`--histories` to reuse an existing converted-history manifest.
All output directories must be fresh. Conversion reads cached human/robot latents
and parquet actions; neither videos nor live simulation are needed.

The grouped per-task split is assigned before noise pairs are scheduled. Shared
recording/demo groups, all histories and all 50 seeds remain together. Split
violations are checked. Original simulator seeds are unavailable in HumanGen,
so underlying scene independence across different recordings remains unverified.
`preparation.json` reports available and selected demos, actual histories/pairs,
shortfalls, and job count. A shared human demo never crosses split boundaries. The index records split counts. The source snapshot
and hashed context files retain collection provenance.

Run one batch first, inspect timing/reconstruction checks, and budget disk space
before submitting more. The 100-pair job default is a starting point, not a measured
runtime ceiling. No jobs are submitted by preparation.

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/09_collect_seen10 --limit 1
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/09_collect_seen10
# Once collection is complete:
python experiments/scripts/noiseicl.py quality \
  --directory experiments/stages/09_collect_seen10
```

The original five-task pilot script remains compatible with its original settings.
The ordinary `plan` command also accepts `--seeds-per-point` for prebuilt indexes.

## Train the new 200M adapter

The new preset is opt-in. The original 42M architecture and checkpoints remain
supported. Export the exact pretrained patch embedding once on CPU:

```bash
python experiments/scripts/noiseicl.py export-embedding \
  --model "$ZERO_WAM_ROOT/checkpoints/zero-wam-posttrain-robotwin" \
  --output experiments/datasets/zerowam_patch_embedding.pt
```

The exporter reads the checkpoint config and only the two patch-projection tensors
from safetensors shards. It records source hashes and rejects incompatible shapes.
It does not load the full backbone into memory or generate replacement weights.

```text
2×2×48 latent patches
  → frozen pretrained Zero-WAM projection: 192 → 3072
  → trainable shared projection: 3072 → 1024
  → 9 blocks, 16 heads, SwiGLU hidden width 4352
  → output projection and unpatchify
  → original noise + predicted correction
```

There are **199,986,880 total / 199,393,984 trainable parameters**. The first
projection is frozen; the width-reduction projection still learns. This reuses
Zero-WAM's input embedding weights, not its contextual transformer activations or
KV cache. Position/modality/chunk embeddings remain adapter-specific. Demo/history
pooling remains unchanged from the baseline; matching the projection does not
remove pooling or make the whole context sequence identical to Zero-WAM's.

After collection and quality checks finish, benchmark a small overfit run first:

```bash
python experiments/scripts/noiseicl.py plan --stage 5 --training-only \
  --dataset experiments/stages/09_collect_seen10 \
  --directory experiments/stages/10_overfit_200m --cluster das6 \
  --adapter-preset zerowam200m \
  --patch-embedding experiments/datasets/zerowam_patch_embedding.pt \
  --overfit-pairs 100 --train-steps 100 --batch 8 --hours 3
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/10_overfit_200m --limit 1
```

The preset fixes width/layers/heads and requires the exported embedding. Training
checks its hash, optimizes trainable parameters only, and reports total/trainable
counts. Saved adapter checkpoints contain the frozen embedding weights, so
inference does not require the separate export or backbone weights for tokenizing.
Architecture changes require a fresh training run; existing 42M weights cannot be
converted into a trained 200M adapter. Benchmark runtime/memory before choosing
full-training steps and batch size. The 250,000 ceiling includes all splits, not
250,000 training-only examples.

## Recover after the earlier distinct-demo preparation error

Conversion already completed if all task counts were printed. After syncing the
fix, reuse its manifest; do not reconvert or delete the converted histories:

```bash
python experiments/scripts/noiseicl.py prepare \
  --trajectories experiments/datasets/seen10_histories/trajectories.jsonl \
  --tasks "${TASKS[@]}" \
  --trajectories-per-task 50 --points 10 --seeds-per-point 50 \
  --output experiments/datasets/seen10_index \
  --directory experiments/stages/09_collect_seen10 \
  --pairs-per-job 100 --cluster das6 --hours 3
```

The obsolete `--demos-per-task` option was replaced with the accurate
`--trajectories-per-task` name. The old validation error occurred before index or
campaign creation; if those paths exist from another attempt, use fresh paths.
This prepares jobs without submitting them. Inspect `preparation.json` for actual
pair counts before submitting the first benchmark job.

## Collection without the unused action-generation pass

Recorded-data collection now stops after teacher video generation, reverse flow,
and forward reconstruction checking. The final student video/action generation
used by live oracle rollouts is skipped. Original noise, action noise, inversion
noise, teacher targets, masks and reconstruction errors are still saved. The
record marks `collection_only: true`. Live oracle rollouts still generate actions.

After syncing the new code on DAS6, plan fresh campaigns: old campaigns are pinned
to the earlier source hash and cannot be resumed with modified code. Keep their
existing outputs; these commands do not overwrite or import them.

Use the existing history index to preserve the same 3,103 contexts and grouped
splits. A one-seed campaign contains 3,103 pairs / 32 jobs at 100 pairs per job.
Start by submitting just one job (100 different contexts, one seed each):

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate zerowam
cd "$ZERO_WAM_ROOT"
module load prun

python experiments/scripts/noiseicl.py plan \
  --stage 4 --contexts experiments/datasets/seen10_index/index.json \
  --seeds-per-point 1 --pairs-per-job 100 \
  --directory experiments/stages/09_collect_seen10_s1_videoonly \
  --cluster das6 --hours 3
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/09_collect_seen10_s1_videoonly --limit 1
# After the first job finishes:
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/09_collect_seen10_s1_videoonly
```

Compare the reported mean pair seconds and reconstruction errors with the earlier
pilot. No speedup is assumed before this run. To collect the remaining one-seed
pilot jobs, submit up to 31 more, within the permitted DAS6 usage window:

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/09_collect_seen10_s1_videoonly \
  --limit 31 --max-concurrent 5
```

If the pilot is satisfactory, plan the full 50-seed collection separately using
the same optimized path. For this index the count is 155,150 pairs / 1,552 jobs:

```bash
python experiments/scripts/noiseicl.py plan \
  --stage 4 --contexts experiments/datasets/seen10_index/index.json \
  --seeds-per-point 50 --pairs-per-job 100 \
  --directory experiments/stages/09_collect_seen10_s50_videoonly \
  --cluster das6 --hours 3
# Run one full-campaign job first; then submit more within your allocation.
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/09_collect_seen10_s50_videoonly --limit 1
```

The pilot seed is also the first replica of the 50-seed plan. Independent campaigns
do not automatically share completed pairs, so these jobs will regenerate that
seed rather than silently mixing artifacts. Keep the one-seed campaign as a
separate pilot. Do not edit the executable code again between planning and running
either campaign. Use fresh directory names if any example output already exists.

## Reuse a fixed context across consecutive seeds

Recorded collection retains one history at a time: its loaded CPU inputs plus
separate clean teacher and student attention-cache snapshots. Each pair gets an
independently reseeded noise generator. Restoring the teacher includes its cached
caption conditioning; restoring the student removes that conditioning. Prediction
tokens are not allowed in stored context snapshots. Job layout and solver settings
are unchanged; live rollouts and replay do not use the collection cache.

Cache tensors share immutable storage: the ICL model appends/prunes by replacing
tensors. Capture/restore copy their dictionary containers, so generated prediction
entries and pruning cannot modify the retained snapshots. A context/file-stat,
model or settings change invalidates reuse. A non-collection server request drops
the retained collection session. Only one context is retained per server worker.

The default budget for retained teacher/student KV tensors is **1024 MiB**.
`--collection-cache-mib 0` disables reuse. If a context exceeds the configured
budget, snapshots are released and its caches are rebuilt normally; loaded
recorded inputs can still be reused. This budget is not a bound on total GPU
memory, which also includes model weights, activations and the active cache.
Do not increase it without checking the pilot's GPU memory usage.

Use several seeds per history to measure reuse; a one-seed campaign has no warm
cache hits. After syncing the updated code, create a fresh ten-seed pilot and run
only its first job:

```bash
python experiments/scripts/noiseicl.py plan \
  --stage 4 --contexts experiments/datasets/seen10_index/index.json \
  --seeds-per-point 10 --pairs-per-job 100 --collection-cache-mib 1024 \
  --directory experiments/stages/09_collect_seen10_s10_cached \
  --cluster das6 --hours 3
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/09_collect_seen10_s10_cached --limit 1
# After completion:
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/09_collect_seen10_s10_cached
```

`collection.context_cache` reports pairs with reuse, cache hits/misses, disabled
pairs, and peak retained MiB. Individual pair records include the same counters
for that pair (normally two hits after the first seed of a retained context).
Check those counters, mean pair time, reconstruction error and job GPU memory.
Reuse is automatic when supported and within budget; no speedup is assumed until
this pilot runs. The current first-job histories are not a full-task benchmark.

For the 50-seed dataset use the same flags with `--seeds-per-point 50` and a fresh
campaign directory such as `09_collect_seen10_s50_cached`. Old campaign source
snapshots cannot be resumed with changed code; keep their outputs. No collected
pairs are automatically imported between campaigns.

## Reuse completed pairs instead of collecting them again

Use `reuse-pairs`, not a manual directory move: pair records contain absolute
paths, original source digests and context hashes. The command matches planned
IDs, noise seeds, context hashes and splits, checks CPU tensors, and rejects
incompatible solver/model-path/dtype/conditioning metadata. This cannot verify
that backbone files were never changed in place; old collection records do not
contain their weight hashes. Keep using the same backbone weights.

Because adding this command changes executable source, first sync the code and
plan a fresh destination before submitting any of its jobs. Retain the same
history index, seed count and base sampling seed. For the ten-seed campaign:

```bash
python experiments/scripts/noiseicl.py plan \
  --stage 4 --contexts experiments/datasets/seen10_index/index.json \
  --seeds-per-point 10 --pairs-per-job 100 --collection-cache-mib 1024 \
  --directory experiments/stages/09_collect_seen10_s10_resume \
  --cluster das6 --hours 3

# Preview: validates matches but does not import data.
python experiments/scripts/noiseicl.py reuse-pairs \
  --directory experiments/stages/09_collect_seen10_s10_resume \
  --sources experiments/stages/09_collect_seen10_s10_cached \
            experiments/stages/09_collect_seen10_s10 \
            experiments/stages/09_collect_seen10_s1_videoonly \
  --mode hardlink

# Import validated matches and update completed-job summaries.
python experiments/scripts/noiseicl.py reuse-pairs \
  --directory experiments/stages/09_collect_seen10_s10_resume \
  --sources experiments/stages/09_collect_seen10_s10_cached \
            experiments/stages/09_collect_seen10_s10 \
            experiments/stages/09_collect_seen10_s1_videoonly \
  --mode hardlink --apply

python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/09_collect_seen10_s10_resume
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/09_collect_seen10_s10_resume \
  --limit 311 --max-concurrent 5
```

Remove any source argument whose campaign no longer exists. Sources are considered
in the listed order; each pair is imported at most once. Completed eligible pairs
from partially completed jobs are included. Unfinished, fallback and out-of-plan
pairs are skipped. A fifty-seed source can supply its matching ten-seed subset.
Context/split/protocol mismatches stop import rather than silently mixing targets.

`hardlink` stores a second filename for the same tensor bytes on the same
filesystem, avoiding payload duplication. It does not create a symlink dependency
on the old filename; unlinking the old tensor does not remove the destination
file. Treat both names as immutable: editing their bytes affects both. Use
`--mode copy` on different filesystems or for independent physical copies. This
command never deletes source files. Keep source campaigns until final quality
checks and provenance review are complete.

Original generation source digests and timings are preserved. The destination
manifest registers imported record/tensor hashes, and `imports/` archives source
records, manifests and available code snapshots. Fully populated jobs are marked
complete. Partly populated jobs run normally and skip their completed pairs.
Rerunning an import is idempotent and can finish an interrupted import; it refuses
a destination with submission attempts, so import before scheduling any jobs.

Reports distinguish `reused_pairs`, `newly_collected_pairs` and
`mean_new_pair_seconds`; the ordinary mean includes original historical generation
times. The usual dataset-quality command validates imported receipts/hashes too.
A partial collection naturally fails the missing-pair checks until the remaining
jobs complete. Do not mix the separate pilot and full datasets by manually copying
files or editing source hashes.

The smaller `zerowam44m` preset also reuses the same frozen patch embedding.
It has 44,309,696 total / 43,716,800 trainable parameters (width 512, eight blocks,
eight heads). See [adapter_comparison.md](adapter_comparison.md) for a controlled
comparison with `zerowam200m` using the completed central dataset.
