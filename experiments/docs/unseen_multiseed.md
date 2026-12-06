# Five unseen tasks: fixed scenes, varied noise

Frozen model: validation-selected 200M checkpoint; correction strength **0.5**.
The strength was chosen using validation video MSE, not unseen success.

## Protocol

- Tasks: `place_bread_basket`, `place_object_scale`, `place_empty_cup`,
  `stamp_seal`, `move_stapler_pad`.
- Deferred: `open_microwave`, `stack_blocks_three`.
- Two requested scene slots per task: **500000, 500001**.
- Five fresh noise seeds per slot: **910001–910005**, checked against collected
  noise seeds. These differ from original signal seeds 1234/5678 and current
  seen-task seed 7654321.
- Four methods: Gaussian (`control`), ICL teacher, inversion oracle, learned 200M.
- **50 matched scene/noise combinations / 200 episodes**, with 10 distinct scene
  slots overall. There are only two scene clusters per task; five noise repeats
  do not provide five independent scenes.
- One fixed cached human demo per task: first published reference in
  `evaluation/robotwin/robotwin_icl_human_videos.py`, also used by original callers.
  The planner prints paths, checks video latent and teacher cached text on CPU,
  and freezes hashes. The same demo is used for both scenes and all seeds.
- No retraining. The training collection is checked for excluded tasks and seed
  overlap. Original HumanGen simulator seeds remain unknown.

Scene selection is shared via a per-task locked registry. The expert searches
once for a feasible scene per slot; its accepted seed and description metadata
are cached across noise jobs. All seeds reuse the accepted scene. Instruction
selection is frozen per slot. Receipts retain this information for registry
recovery. Actual simulator setup still runs every episode; errors remain errors,
not replacements after acceptance. This controls requested/accepted scene and
instruction identities, not bitwise deterministic physics.

## Sync source locally

Wait for existing jobs using this source checkout to finish before changing code.
Set the actual SSH host (or use existing shell variables):

```bash
DAS6_LOGIN='pcurvo@YOUR_DAS6_HOST'
DAS6_REPO='/var/scratch/pcurvo/nbhagat-workspace/src/Zero-WAM'
rsync -avh --relative \
  experiments/noiseicl/{cli,execution,reporting,unseen}.py \
  experiments/runtime/scenes.py \
  evaluation/robotwin/eval_policy_client_openpi.py \
  "$DAS6_LOGIN:$DAS6_REPO/"
```

## Plan and run one smoke scene on DAS6

```bash
cd "$ZERO_WAM_ROOT"
python experiments/scripts/noiseicl.py unseen-rollouts \
  --training experiments/stages/11_full_compare/200m \
  --directory experiments/stages/17_unseen_multiseed/200m \
  --latent-root "${ICL_LATENT_ROOT:-$ZERO_WAM_ROOT/data/HumanGen/human_latents/robotwin}" \
  --scenes 2 --scene-start 500000 \
  --noise-seeds 910001 910002 910003 910004 910005 \
  --scale 0.5 --hours 4 --episode-timeout 7200

python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/17_unseen_multiseed/200m --limit 1
```

Planning creates 50 jobs but does not submit automatically. Use a fresh directory.
Missing demo or cached text is an error before creating the campaign; do not
substitute another demo based on observed performance. If the latent cache lives
elsewhere, supply its real `--latent-root`. No raw video is needed once cached.

After the smoke job finishes, report and verify all four methods completed;
check the task's `trials/.../config.json` files if results are incomplete:

```bash
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/17_unseen_multiseed/200m
```

## Submit the rest and report

After smoke compatibility/runtime checks pass:

```bash
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/17_unseen_multiseed/200m \
  --limit 50 --max-concurrent 3
```

After completion:

```bash
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/17_unseen_multiseed/200m --plots
```

Expect ten valid matched **episodes per method per task**: two scenes × five noise
seeds, not ten distinct scenes. `trials.csv` preserves per-job sampling seed,
requested scene, accepted scene, instruction and demo path. Pairing uses campaign,
scene slot **and noise seed**. Bootstrap resampling groups noise repeats by actual
accepted scene; only two scenes per task makes uncertainty estimates coarse.
All methods must complete a scene/noise combination before it is scored. Inspect
completeness and compare per-seed outcomes rather than interpreting only a pooled
mean. Retain the full-strength seen results as a separate evaluation population.

If a job fails, inspect logs before `submit --retry`; completed method episodes
remain cached. Do not retry completed policy failures. The four-hour allocation
and two-hour per-client timeout are initial budgets, not runtime guarantees.

## Copy small results locally

```bash
LOCAL_DIR='implementation/results/inspection-results/full_compare/stages/17_unseen_multiseed/200m'
mkdir -p "$LOCAL_DIR"
rsync -avh \
  --include='analysis.json' --include='success.csv' --include='trials.csv' \
  --include='success.png' --exclude='*' \
  "$DAS6_LOGIN:$DAS6_REPO/experiments/stages/17_unseen_multiseed/200m/" \
  "$LOCAL_DIR/"
```

## Compute-saving amendment: omit oracle from remaining jobs

After the completed smoke test, the primary evaluation was reduced to ICL,
Gaussian and learned 200M: **150 primary episodes**, plus any already completed
oracle episodes retained as supplementary evidence. This change is motivated by
compute cost, not by excluding an unsuccessful policy outcome.

Wait until no campaign jobs are queued/running. Sync only the amendment files:

```bash
rsync -avh --relative experiments/noiseicl/{cli,methods}.py \
  "$DAS6_LOGIN:$DAS6_REPO/"
```

On DAS6:

```bash
cd "$ZERO_WAM_ROOT"
python experiments/scripts/noiseicl.py drop-oracle \
  --directory experiments/stages/17_unseen_multiseed/200m
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/17_unseen_multiseed/200m --plots
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/17_unseen_multiseed/200m \
  --limit 50 --max-concurrent 3
```

The amendment archives the original manifest/source under `amendments/`, retains
job submissions, and leaves completed summaries/episodes untouched. All primary
jobs then declare the same three methods, so reports use three-way matching.
Completed oracle results remain on disk and in the original smoke summary; they
are not included in the amended primary success table. Completed smoke jobs are
skipped by submission. For previously submitted failed jobs, inspect their errors
before using `submit --retry`.

The command refuses active jobs, changed frozen inputs and unrelated source edits.
Do not overwrite the source digest manually or delete the original campaign.
Regenerate `report --plots` again after the remaining runs finish.
