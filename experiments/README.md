# NoiseICL experiments

Plan on the execution cluster: campaign files contain absolute paths. Planning
never submits jobs. Installation: [INSTALL.md](../INSTALL.md).

| Stage | Workload | Input |
| --- | --- | --- |
| 1 smoke | Seven unseen tasks, one scene, ICL/control/oracle | Model, RoboTwin assets, human references |
| 2 signal | Multi-scene matched evaluation | Same as smoke |
| 3 benchmark | First 100 noise pairs | Grouped seen-task context index |
| 4 collect | Recorded-history inversion pairs | Grouped context index |
| 5 train_evaluate | Adapter training and seen/unseen evaluation | Completed collection campaign |

## Start a campaign

```bash
source "$HOME/nbhagat-workspace-env.sh"
conda activate robotwin
cd "$ZERO_WAM_ROOT"
module load prun

python experiments/scripts/noiseicl.py plan --stage 1 --cluster das6 \
  --directory experiments/stages/01_smoke
python experiments/scripts/noiseicl.py submit \
  --directory experiments/stages/01_smoke --limit 1
python experiments/scripts/noiseicl.py report \
  --directory experiments/stages/01_smoke --plots
```

Check the first job before submitting more. Each job requests one GPU; walltime
is an allocation budget. `submit --limit N` bounds submissions, and
`--max-concurrent N` bounds a submitted array. Completed jobs are skipped.
Use `submit --retry` for inactive incomplete jobs after checking Slurm state.

Source hashes are pinned when planning. Finish syncing executable changes before
planning; use a fresh campaign after code or training-setting changes. Do not
sync cleanup changes into a checkout used by an active campaign.

## Collection and training

- [Scaled collection](docs/scaled_collection.md): task selection, downloads, preparation and pair reuse.
- [Recorded-history pilot](docs/recorded_collection.md): smaller pilot, data schema and split repair.
- [Training](docs/training.md): dataset audit, overfit checks, full training and checkpoint selection.
- [Residual ViT presets](docs/adapter_comparison.md): 44M/200M models with frozen patch embeddings.
- [Flow DiT](docs/noise_dit.md): velocity objective, five-step inference and DAS6 commands.
- [LoRA refiner](docs/lora_refiner.md): pretrained transformer adaptation.

Collection and training use `zerowam`. Live evaluation also requires the
`robotwin` environment. Shared dataset/history paths must remain available.
The seven unseen tasks are excluded from training and tuning.

## Evaluation and maintenance

| Guide | Purpose |
| --- | --- |
| [Method](docs/noise_inversion.md) | Matched-history teacher, inversion and student protocol |
| [Learned diagnostics](docs/learned_diagnostics.md) | Noise accuracy, demo swaps and recorded video replay |
| [Live rollouts](docs/learned_rollouts.md) | Matched learned/ICL/control/oracle trials |
| [Unseen multiseed](docs/unseen_multiseed.md) | Held-out live evaluation |
| [Full adapter evaluation](docs/full_adapter_evaluation.md) | 44M/200M comparison workflow |
| [ICL sensitivity](docs/icl_sensitivity.md) | Recorded video-noise perturbations |
| [Policy sensitivity](docs/policy_sensitivity.md) | Action and live perturbation diagnostics |
| [Running and resuming](docs/running.md) | Arrays, retries and report merging |
| [Outputs](docs/outputs.md) | Artifacts and checkpoint locations |
| [Development](docs/development.md) | Code layout and checks |

Run `python experiments/scripts/noiseicl.py --help` for all commands.
