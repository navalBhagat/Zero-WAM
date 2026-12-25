"""Plan, submit and run five NoiseICL campaigns; collection input is explicit."""

import argparse
import json
from pathlib import Path

from .config import PRETRAINED_ADAPTER_PRESETS, Settings, STAGES
from wan_va.noise_inversion.dataset import index_contexts
from .planning import plan
from .reporting import quality_report, report
from .submission import submit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.add_argument("--stage", type=int, choices=STAGES, required=True)
    p.add_argument("--cluster", choices=("das6", "snellius"), default="das6")
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--scenes", type=int)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--hours", type=float, default=3)
    p.add_argument("--contexts", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--pairs-per-job", type=int, default=25)
    p.add_argument(
        "--collection-cache-mib",
        type=int,
        default=1024,
        help="Retained teacher/student context budget; 0 disables reuse",
    )
    p.add_argument("--seeds-per-point", type=int, default=2)
    p.add_argument("--train-steps", type=int, default=5000)
    p.add_argument("--learning-rate", type=float, default=Settings.learning_rate)
    p.add_argument("--weight-decay", type=float, default=Settings.weight_decay)
    p.add_argument(
        "--validate-every",
        type=int,
        default=Settings.validate_every,
        help="Validate and save training state every N optimizer steps; also at the final step",
    )
    p.add_argument(
        "--adapter-preset",
        choices=("baseline", "zerowam-lora", *PRETRAINED_ADAPTER_PRESETS),
        default="baseline",
    )
    p.add_argument("--patch-embedding", type=Path)
    p.add_argument(
        "--lora-backbone", type=Path,
        help="Full local Zero-WAM checkpoint, or its transformer directory",
    )
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction, default=True,
    )
    p.add_argument("--architecture", choices=("vit", "mlp", "dit"), default="vit")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--overfit-pairs", type=int, default=0)
    p.add_argument(
        "--skip-dataset-audit", action="store_true",
        help="Skip the planning-time full dataset audit for an unchanged dataset",
    )
    p.add_argument(
        "--training-only",
        action="store_true",
        help="Stage 5: train without scheduling simulator evaluation",
    )
    p.add_argument("--batch", type=int, default=64)
    s = commands.add_parser("submit")
    s.add_argument("--directory", type=Path, required=True)
    s.add_argument("--limit", type=int, default=1)
    s.add_argument("--retry", action="store_true")
    s.add_argument(
        "--max-concurrent",
        type=int,
        help="Submit an array with at most this many GPU jobs running",
    )
    r = commands.add_parser("run")
    r.add_argument("--directory", type=Path, required=True)
    r.add_argument("--job", required=True)
    a = commands.add_parser("report")
    a.add_argument("--directory", type=Path, required=True)
    a.add_argument("--plots", action="store_true")
    a.add_argument(
        "--campaigns",
        type=Path,
        nargs="+",
        help="Combine existing campaign report CSVs into --directory",
    )
    comparison = commands.add_parser("compare-training", help="Plot saved validation and test noise MSE on CPU")
    comparison.add_argument("--campaigns", type=Path, nargs="+", required=True)
    comparison.add_argument("--labels", nargs="+")
    comparison.add_argument("--directory", type=Path, required=True)
    q = commands.add_parser(
        "quality",
        help="Audit pair tensors, split separation, and reconstruction errors on CPU",
    )
    q.add_argument("--directory", type=Path, required=True)
    q.add_argument(
        "--output", type=Path, help="Report directory; defaults to CAMPAIGN/quality"
    )
    q.add_argument(
        "--metadata-only",
        action="store_true",
        help="Skip tensor contents; check record metadata only",
    )
    q.add_argument(
        "--worst", type=int, default=10, help="Number of highest-error examples to list"
    )
    split = commands.add_parser(
        "resplit", help="Create a per-task grouped split view; reuse collected tensors"
    )
    split.add_argument(
        "--directory", type=Path, required=True, help="Completed source collection"
    )
    split.add_argument(
        "--output", type=Path, required=True, help="Fresh dataset-view directory"
    )
    split.add_argument("--seed", type=int, default=1234)
    diagnostics = commands.add_parser(
        "diagnose", help="Plan held-out accuracy, demo swaps, and frozen-model replay"
    )
    diagnostics.add_argument(
        "--replay-scales", type=float, nargs="+",
        help="Frozen replay strengths including 0 and 1; e.g. 0 0.5 1",
    )
    diagnostics.add_argument("--split", choices=("val", "test"), default="val")
    diagnostics.add_argument("--dataset", type=Path, required=True)
    diagnostics.add_argument("--checkpoint", type=Path, required=True)
    diagnostics.add_argument("--directory", type=Path, required=True)
    diagnostics.add_argument("--cluster", choices=("das6", "snellius"), default="das6")
    diagnostics.add_argument("--hours", type=float, default=3)
    diagnostics.add_argument("--contexts-per-task", type=int, default=5)
    diagnostics.add_argument("--repeats", type=int, default=3)
    diagnostics.add_argument("--seed", type=int, default=1234)
    diagnostics.add_argument("--previews-per-task", type=int, default=1)
    inspection = commands.add_parser(
        "inspect-replay", help="Review saved replay cases and correction sizes on CPU"
    )
    inspection.add_argument("--directory", type=Path, required=True)
    inspection.add_argument(
        "--bundle",
        action="store_true",
        help="Package reports, records and existing previews; no tensors/checkpoints",
    )
    sweep = commands.add_parser(
        "sweep-strength", help="Plan a fixed-validation-case correction-strength sweep"
    )
    sweep.add_argument("--source", type=Path, required=True)
    sweep.add_argument("--directory", type=Path, required=True)
    sweep.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    sweep.add_argument("--hours", type=float, default=3)
    direct = commands.add_parser(
        "validation-strength", help="Plan a direct validation sweep; optionally submit all dependencies"
    )
    direct.add_argument("--training", type=Path, required=True)
    direct.add_argument("--directory", type=Path, required=True)
    direct.add_argument("--contexts-per-task", type=int, default=5)
    direct.add_argument("--seed", type=int, default=7654321)
    direct.add_argument("--scales", type=float, nargs="+", default=[0, 0.25, 0.5, 1])
    direct.add_argument("--hours", type=float, default=3)
    direct.add_argument("--submit", action="store_true")
    direct.add_argument("--max-concurrent", type=int, default=2)
    sensitivity = commands.add_parser("icl-sensitivity", help="Plan paired ICL perturbation replay on validation histories")
    sensitivity.add_argument("--source", type=Path, required=True)
    sensitivity.add_argument("--directory", type=Path, required=True)
    sensitivity.add_argument("--tasks", nargs="+")
    sensitivity.add_argument("--contexts-per-task", type=int, default=3)
    sensitivity.add_argument("--seeds-per-context", type=int, default=3)
    sensitivity.add_argument("--seed", type=int, default=7654321)
    sensitivity.add_argument("--hours", type=float, default=3)
    sensitivity.add_argument(
        "--multipliers", type=float, nargs="+",
        default=[0, 0.25, 0.5, 0.75, 1, 1.5, 2],
        help="Delta RMS multipliers; same direction at every size; include 0 and 1",
    )
    rollout = commands.add_parser(
        "rollouts", help="Plan matched live seen-task evaluation; no retraining"
    )
    rollout.add_argument("--split", choices=("val", "test"), default="val")
    rollout.add_argument("--dataset", type=Path, required=True)
    rollout.add_argument("--checkpoint", type=Path, required=True)
    rollout.add_argument("--directory", type=Path, required=True)
    rollout.add_argument("--cluster", choices=("das6", "snellius"), default="das6")
    rollout.add_argument("--scenes", type=int, default=5)
    rollout.add_argument("--scene-start", type=int, default=200000)
    rollout.add_argument("--seed", type=int, default=1234)
    rollout.add_argument("--scale", type=float, default=0.25)
    rollout.add_argument("--hours", type=float, default=3)
    rerun = commands.add_parser(
        "rerun-learned", help="Run only learned episodes, reusing completed matched controls"
    )
    rerun.add_argument("--source", type=Path, required=True)
    rerun.add_argument("--checkpoint", type=Path, required=True)
    rerun.add_argument("--directory", type=Path, required=True)
    rerun.add_argument("--scale", type=float, default=0.5)
    rerun.add_argument("--hours", type=float, default=3)
    unseen = commands.add_parser("unseen-rollouts", help="Plan fixed-scene multi-noise-seed held-out evaluation")
    unseen.add_argument("--training", type=Path, required=True)
    unseen.add_argument("--directory", type=Path, required=True)
    unseen.add_argument("--latent-root", type=Path)
    unseen.add_argument("--scenes", type=int, default=2)
    unseen.add_argument("--scene-start", type=int, default=500000)
    unseen.add_argument("--noise-seeds", type=int, nargs="+", default=[910001, 910002, 910003, 910004, 910005])
    unseen.add_argument("--scale", type=float, default=0.5)
    unseen.add_argument("--hours", type=float, default=4)
    unseen.add_argument("--episode-timeout", type=int, default=7200)
    omit = commands.add_parser("drop-oracle", help="Archive an inactive unseen campaign and retain only ICL/Gaussian/learned")
    omit.add_argument("--directory", type=Path, required=True)
    repair = commands.add_parser(
        "repair-rollouts", help="Preserve completed episodes and record rollout orchestration fixes"
    )
    repair.add_argument("--directory", type=Path, required=True)
    repair.add_argument("--hours", type=float, default=4)
    repair.add_argument("--episode-timeout", type=int, default=7200)
    prepare = commands.add_parser(
        "prepare", help="Prepare a scalable recorded-history collection; no submission"
    )
    sources = prepare.add_mutually_exclusive_group(required=True)
    sources.add_argument("--trajectories", type=Path)
    sources.add_argument("--humangen-root", type=Path)
    prepare.add_argument("--histories", type=Path)
    prepare.add_argument("--tasks", nargs="+", required=True)
    prepare.add_argument(
        "--trajectories-per-task",
        type=int,
        default=50,
        help="Robot recordings per task; human demos may be shared",
    )
    prepare.add_argument("--points", type=int, default=10)
    prepare.add_argument("--seeds-per-point", type=int, default=50)
    prepare.add_argument("--pairs-per-job", type=int, default=100)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--directory", type=Path, required=True)
    prepare.add_argument("--cluster", choices=("das6", "snellius"), default="das6")
    prepare.add_argument("--hours", type=float, default=3)
    prepare.add_argument("--seed", type=int, default=1234)
    reuse = commands.add_parser(
        "reuse-pairs", help="Import matching completed pairs; dry run unless --apply"
    )
    reuse.add_argument("--directory", type=Path, required=True)
    reuse.add_argument("--sources", type=Path, nargs="+", required=True)
    reuse.add_argument("--mode", choices=("copy", "hardlink"), default="copy")
    reuse.add_argument("--apply", action="store_true")
    export = commands.add_parser(
        "export-embedding", help="Export frozen Zero-WAM patch projection on CPU"
    )
    export.add_argument("--model", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    i = commands.add_parser("index")
    i.add_argument("--trajectories", type=Path, required=True)
    i.add_argument("--output", type=Path, required=True)
    i.add_argument("--tasks", type=int, default=5)
    i.add_argument("--trajectories-per-task", type=int, default=20)
    i.add_argument("--points", type=int, default=10)
    commands.add_parser(
        "schema", help="Print required recorded-trajectory JSONL fields"
    )
    args = parser.parse_args()
    try:
        if args.command == "plan":
            if args.adapter_preset == "zerowam-lora" and args.architecture != "vit":
                raise ValueError("LoRA reuses the pretrained transformer; omit --architecture mlp")
            preset = PRETRAINED_ADAPTER_PRESETS.get(args.adapter_preset, {})
            preset_architecture = preset.get("architecture", "vit")
            if preset and (
                args.stage != 5
                or args.architecture not in ("vit", preset_architecture)
            ):
                raise ValueError(
                    f"{args.adapter_preset} requires stage 5 and "
                    f"architecture {preset_architecture}"
                )
            if preset and not args.patch_embedding:
                raise ValueError(
                    f"{args.adapter_preset} requires --patch-embedding exported from Zero-WAM"
                )
            if args.patch_embedding and not preset:
                raise ValueError(
                    "--patch-embedding requires a pretrained Zero-WAM adapter preset"
                )
            settings = Settings(
                stage=args.stage,
                cluster=args.cluster,
                scene_count=(
                    args.scenes
                    if args.scenes is not None
                    else (20 if args.stage in (2, 5) else 1)
                ),
                sampling_seed=args.seed,
                hours=args.hours,
                pairs_per_job=args.pairs_per_job,
                collection_cache_mib=args.collection_cache_mib,
                seeds_per_point=args.seeds_per_point,
                train_steps=args.train_steps,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                validate_every=args.validate_every,
                effective_batch=args.batch,
                architecture=(
                    "zerowam_lora"
                    if args.adapter_preset == "zerowam-lora"
                    else preset.get("architecture", args.architecture)
                ),
                lora_backbone=(
                    str(args.lora_backbone.resolve()) if args.lora_backbone else None
                ),
                lora_rank=args.lora_rank,
                lora_alpha=args.lora_alpha,
                gradient_checkpointing=args.gradient_checkpointing,
                width=preset.get("width", args.width),
                layers=preset.get("layers", args.layers),
                heads=preset.get("heads", args.heads),
                embedding_width=preset.get("embedding_width", 0),
                ffn_width=preset.get("ffn_width", 0),
                patch_embedding=(
                    str(args.patch_embedding.resolve())
                    if args.patch_embedding
                    else None
                ),
                overfit_pairs=args.overfit_pairs,
                training_only=args.training_only,
                skip_dataset_audit=args.skip_dataset_audit,
            )
            manifest = plan(args.directory, settings, args.contexts, args.dataset)
            print(
                f"Stage {args.stage} ({manifest['stage']}): {len(manifest['jobs'])} jobs planned. No submission."
            )
        elif args.command == "submit":
            if args.limit < 1:
                raise ValueError("--limit must be positive")
            print(
                json.dumps(
                    submit(args.directory, args.limit, args.retry, args.max_concurrent)
                )
            )
        elif args.command == "run":
            from .execution import execute

            execute(args.directory, args.job)
        elif args.command == "index":
            rows = index_contexts(
                args.trajectories,
                args.output,
                args.points,
                args.tasks,
                args.trajectories_per_task,
            )
            print(
                f"Indexed {len(rows)} grouped history points; split assignment precedes Gaussian seeds."
            )
        elif args.command == "compare-training":
            from .training_comparison import compare_training

            print(json.dumps(compare_training(args.campaigns, args.directory, args.labels), indent=2))
        elif args.command == "report":
            print(
                json.dumps(report(args.directory, args.plots, args.campaigns), indent=2)
            )
        elif args.command == "reuse-pairs":
            from .reuse import import_pairs

            print(
                json.dumps(
                    import_pairs(args.directory, args.sources, args.apply, args.mode),
                    indent=2,
                )
            )
        elif args.command == "export-embedding":
            from wan_va.noise_inversion.embedding import export_embedding

            print(json.dumps(export_embedding(args.model, args.output), indent=2))
        elif args.command == "prepare":
            from .preparation import prepare_collection

            from .config import UNSEEN_TASKS

            if len(set(args.tasks)) != len(args.tasks) or set(args.tasks) & set(
                UNSEEN_TASKS
            ):
                raise ValueError(
                    "Choose distinct seen tasks; held-out tasks are excluded"
                )
            if (
                min(
                    args.trajectories_per_task,
                    args.points,
                    args.seeds_per_point,
                    args.pairs_per_job,
                )
                < 1
            ):
                raise ValueError("Collection counts must be positive")
            source = args.trajectories
            if args.humangen_root:
                if not args.histories:
                    raise ValueError(
                        "--humangen-root requires a fresh --histories directory"
                    )
                if args.output.exists() or args.directory.exists():
                    raise FileExistsError("Choose fresh index and campaign directories")
                from wan_va.noise_inversion.humangen import convert

                source = convert(args.humangen_root, args.histories, args.tasks)
            summary = prepare_collection(
                source,
                args.output,
                args.directory,
                args.tasks,
                args.trajectories_per_task,
                args.points,
                args.seeds_per_point,
                args.pairs_per_job,
                args.cluster,
                args.hours,
                args.seed,
            )
            print(json.dumps(summary, indent=2))
            print("Prepared collection. No submission.")
        elif args.command == "unseen-rollouts":
            from .unseen import plan_unseen

            manifest = plan_unseen(
                args.directory, args.training, args.latent_root, args.scenes,
                args.scene_start, args.noise_seeds, args.scale, args.hours,
                args.episode_timeout,
            )
            print(f"Planned {len(manifest['jobs'])} matched jobs, {4 * len(manifest['jobs'])} episodes. No submission.")
        elif args.command == "drop-oracle":
            from .methods import drop_oracle

            print(json.dumps(drop_oracle(args.directory), indent=2))
        elif args.command == "repair-rollouts":
            from .recovery import repair_rollouts

            print(json.dumps(repair_rollouts(
                args.directory, args.hours, args.episode_timeout
            ), indent=2))
        elif args.command == "rerun-learned":
            from .learned_rerun import plan_learned_rerun

            manifest = plan_learned_rerun(
                args.directory, args.source, args.checkpoint, args.scale, args.hours,
            )
            print(f"Planned {len(manifest['jobs'])} learned-only episodes; "
                  "ICL/Gaussian/oracle controls reused. No submission.")
        elif args.command == "rollouts":
            from .rollouts import plan_rollouts

            manifest = plan_rollouts(
                args.directory,
                args.dataset,
                args.checkpoint,
                args.cluster,
                args.scenes,
                args.scene_start,
                args.seed,
                args.scale,
                args.hours,
                split=args.split,
            )
            print(
                f"Planned {len(manifest['jobs'])} matched rollout jobs, four methods each. No submission."
            )
        elif args.command == "inspect-replay":
            from .inspection import write_inspection

            print(json.dumps(write_inspection(args.directory, args.bundle), indent=2))
        elif args.command == "icl-sensitivity":
            from .sensitivity import plan_sensitivity

            manifest = plan_sensitivity(
                args.directory, args.source, args.tasks, args.contexts_per_task,
                args.seeds_per_context, args.seed, args.hours,
                multipliers=args.multipliers,
            )
            print(f"Planned {len(manifest['diagnostics']['replay_ids'])} validation pairs. No submission.")
            print(json.dumps(manifest["diagnostics"]["sensitivity"], indent=2))
        elif args.command == "validation-strength":
            from .strength import plan_validation_strength, submit_validation_strength

            if args.max_concurrent < 1:
                raise ValueError("Concurrency limit must be positive")
            manifest = plan_validation_strength(
                args.directory, args.training, args.contexts_per_task,
                args.seed, args.scales, args.hours,
            )
            print(f"Planned {len(manifest['jobs'])} jobs in {args.directory}")
            if args.submit:
                print(json.dumps(submit_validation_strength(
                    args.directory, args.max_concurrent
                ), indent=2))
        elif args.command == "sweep-strength":
            from .inspection import plan_strength_sweep

            manifest = plan_strength_sweep(
                args.directory, args.source, args.scales, args.hours
            )
            print(
                f"Planned {len(manifest['jobs'])} strength-sweep jobs on the saved replay cases. No submission."
            )
        elif args.command == "diagnose":
            from .diagnostics import plan_diagnostics

            print(
                f"Freezing {args.split} cases, demo swaps, and input hashes...", flush=True
            )
            manifest = plan_diagnostics(
                args.directory,
                args.dataset,
                args.checkpoint,
                args.cluster,
                args.hours,
                args.contexts_per_task,
                args.repeats,
                args.seed,
                args.previews_per_task,
                split=args.split,
                replay_scales=args.replay_scales,
            )
            spec = manifest["diagnostics"]
            print(
                f"Planned {len(spec['cases'])} {args.split} pairs, {len(spec['replay_ids'])} replay pairs, "
                f"{len(manifest['jobs'])} jobs. No submission."
            )
        elif args.command == "resplit":
            from wan_va.noise_inversion.resplit import resplit_collection

            print(
                json.dumps(
                    resplit_collection(args.directory, args.output, args.seed), indent=2
                )
            )
        elif args.command == "quality":
            if args.worst < 1:
                raise ValueError("--worst must be positive")
            output = args.output or args.directory / "quality"
            print(
                "Checking dataset on CPU; reports will be written to " + str(output),
                flush=True,
            )
            result = quality_report(
                args.directory, output, not args.metadata_only, args.worst
            )
            print(json.dumps(result, indent=2))
            print(f"Quality reports: {output.resolve()}")
            if not result["passed"]:
                raise SystemExit(1)
        else:
            print(
                json.dumps(
                    dict(
                        task="seen_task_name",
                        trajectory_id="trajectory_001",
                        scene_id="scene_001",
                        simulator_seed=100000,
                        demo_id="demo_001",
                        demo_latent="/data/human.pth",
                        initial="/data/trajectory/initial.pt",
                        history="/data/trajectory/history",
                        chunk_count=38,
                    ),
                    indent=2,
                )
            )
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
