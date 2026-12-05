"""Held-out noise accuracy and controlled human-demonstration swaps."""

from collections import defaultdict
from pathlib import Path
import statistics

import torch

from .adapter import load_adapter
from .artifacts import save_tensors
from .dataset import load_example, load_examples, stable_id
from .latents import reshape_latent
from .records import file_sha256, read_json, save_json


def verify_inputs(inputs: dict) -> None:
    for path, expected in inputs.items():
        if file_sha256(path) != expected:
            raise ValueError(f"Diagnostic input changed since planning: {path}")


def prepare_cases(dataset, checkpoint, repeats=3, seed=1234, split="val"):
    """Freeze pairs and swaps from one held-out split."""
    if split not in ("val", "test"):
        raise ValueError("Diagnostics split must be val or test")
    rows = [
        (record, context)
        for record, context in load_examples(dataset)
        if context["split"] == split
    ]
    pools = defaultdict(set)
    for _, context in rows:
        pools[context["task"]].add(context["demo_latent"])
    if len(pools) < 2 or any(len(pool) < 2 for pool in pools.values()):
        raise ValueError(
            "Demo swaps need at least two tasks and two demos per task in the selected split"
        )
    if repeats < 1:
        raise ValueError("Demo-swap repeats must be positive")
    pools = {task: sorted(paths) for task, paths in sorted(pools.items())}
    tasks = list(pools)
    inputs = {}

    def remember(path):
        path = str(Path(path).resolve())
        if path not in inputs:
            inputs[path] = file_sha256(path)
        return path

    remember(checkpoint)
    remember(Path(dataset) / "manifest.json")
    cases = []
    for record, context in rows:
        task = context["task"]
        own_pool = pools[task]
        own_index = own_pool.index(context["demo_latent"])
        swaps = []
        for repeat in range(repeats):
            same = own_pool[
                (own_index + 1 + repeat % (len(own_pool) - 1)) % len(own_pool)
            ]
            other_tasks = [name for name in tasks if name != task]
            offset = int(stable_id(seed, record["context"])[:8], 16)
            other_task = other_tasks[(offset + repeat) % len(other_tasks)]
            other_pool = pools[other_task]
            different = other_pool[(offset + repeat) % len(other_pool)]
            swaps.append(dict(same_task=same, different_task=different))
        paths = [
            Path(dataset) / "pairs" / record["id"] / "record.json",
            record["context"],
            record["pair"],
            context["initial"],
            context["demo_latent"],
        ]
        paths += context["history"]
        paths += [path for swap in swaps for path in swap.values()]
        case = dict(
            id=record["id"],
            record=record,
            task=task,
            context=record["context"],
            chunk=context["chunk"],
            swaps=swaps,
        )
        case["inputs"] = {
            remember(path): inputs[str(Path(path).resolve())] for path in paths
        }
        cases.append(case)
    return cases, inputs


def replay_sample(cases, contexts_per_task=5, seed=1234):
    """Cover early/late histories per task and retain both seeds for each history."""
    if contexts_per_task < 1:
        raise ValueError("Replay contexts per task must be positive")
    tasks = defaultdict(dict)
    for case in cases:
        tasks[case["task"]][case["context"]] = case
    chosen = set()
    for task, contexts in sorted(tasks.items()):
        ordered = sorted(
            contexts, key=lambda path: (contexts[path]["chunk"], stable_id(seed, path))
        )
        count = min(contexts_per_task, len(ordered))
        indices = {
            round(i * (len(ordered) - 1) / max(count - 1, 1)) for i in range(count)
        }
        chosen.update(ordered[index] for index in indices)
    return [case["id"] for case in cases if case["context"] in chosen]


def masked_mse(prediction, target, mask):
    return float(
        ((prediction.float() - target.float()).square() * mask).sum()
        / mask.sum().clamp_min(1)
    )


def summarize_noise(rows):
    # Average repeated swaps per pair first; repeats are not independent examples.
    paired = defaultdict(list)
    for row in rows:
        paired[(row["task"], row["condition"], row["id"])].append(row)
    tasks = defaultdict(list)
    for (task, condition, _), values in paired.items():
        tasks[(task, condition)].append(
            dict(
                mse=statistics.mean(row["noise_mse"] for row in values),
                baseline=values[0]["zero_residual_mse"],
                context=values[0]["context"],
            )
        )
    summary = []
    for (task, condition), values in sorted(tasks.items()):
        mse = statistics.mean(row["mse"] for row in values)
        baseline = statistics.mean(row["baseline"] for row in values)
        summary.append(
            dict(
                task=task,
                condition=condition,
                pairs=len(values),
                contexts=len({row["context"] for row in values}),
                mse=mse,
                zero_residual_mse=baseline,
                reduction_percent=100 * (1 - mse / baseline) if baseline else None,
            )
        )
    correct = {
        row["task"]: row["mse"] for row in summary if row["condition"] == "correct"
    }
    for row in summary:
        row["mse_increase_vs_correct"] = row["mse"] - correct[row["task"]]
    macro = {}
    for condition in sorted({row["condition"] for row in summary}):
        values = [row for row in summary if row["condition"] == condition]
        macro[condition] = dict(
            mse=statistics.mean(row["mse"] for row in values),
            zero_residual_mse=statistics.mean(
                row["zero_residual_mse"] for row in values
            ),
        )
        mse, baseline = macro[condition]["mse"], macro[condition]["zero_residual_mse"]
        macro[condition]["reduction_percent"] = (
            100 * (1 - mse / baseline) if baseline else None
        )
    return dict(tasks=summary, macro=macro)


def prediction_record(directory, case, checkpoint_hash):
    path = Path(directory) / "cases" / case["id"] / "record.json"
    record = read_json(path)
    expected = dict(case_signature=stable_id(case), checkpoint_sha256=checkpoint_hash)
    if not record or any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Missing/stale adapter predictions: {path}")
    if (
        record.get("prediction")
        and file_sha256(record["prediction"]) != record["prediction_sha256"]
    ):
        raise ValueError(f"Saved adapter prediction changed: {path}")
    return record


@torch.no_grad()
def run_adapter_diagnostics(spec, output):
    output = Path(output)
    print("Verifying frozen diagnostic inputs and checkpoint...", flush=True)
    verify_inputs(spec["inputs"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_adapter(spec["checkpoint"], device)
    checkpoint_hash = spec["inputs"][spec["checkpoint"]]
    all_rows = []
    for index, case in enumerate(spec["cases"], 1):
        try:
            saved = prediction_record(output, case, checkpoint_hash)
        except ValueError:
            saved = None
        if saved is not None:
            all_rows.extend(saved["rows"])
            continue
        context = read_json(case["context"])
        original, target, mask, demo, robot, actions = load_example(
            case["record"], context, device
        )
        baseline = masked_mse(original, target, mask)
        correct = model(original, demo, robot, actions, case["chunk"])
        conditions = [("correct", 0, context["demo_latent"], correct)]
        rows, predictions = [], {"learned": correct.cpu()}
        for repeat, swap in enumerate(case["swaps"]):
            for condition, path in swap.items():
                data = torch.load(path, map_location="cpu", weights_only=True)
                swapped_demo = reshape_latent(data["latent"], data).to(
                    device=device, dtype=torch.float32
                )
                predicted = model(original, swapped_demo, robot, actions, case["chunk"])
                conditions.append((condition, repeat, path, predicted))
        for condition, repeat, demo_path, predicted in conditions:
            if not torch.isfinite(predicted).all():
                raise ValueError(f"Nonfinite predicted noise: {case['id']}/{condition}")
            rows.append(
                dict(
                    id=case["id"],
                    task=case["task"],
                    context=case["context"],
                    chunk=case["chunk"],
                    seed=case["record"]["seed"],
                    condition=condition,
                    repeat=repeat,
                    demo=demo_path,
                    noise_mse=masked_mse(predicted, target, mask),
                    zero_residual_mse=baseline,
                )
            )
            if repeat == 0 and condition in ("same_task", "different_task"):
                name = "same_demo" if condition == "same_task" else "wrong_demo"
                predictions[name] = predicted.cpu()
        directory = output / "cases" / case["id"]
        saved = dict(
            case_signature=stable_id(case), checkpoint_sha256=checkpoint_hash, rows=rows
        )
        if case["id"] in spec["replay_ids"]:
            path = directory / "predictions.pt"
            save_tensors(path, **predictions)
            saved.update(
                prediction=str(path.resolve()), prediction_sha256=file_sha256(path)
            )
        save_json(directory / "record.json", saved)
        all_rows.extend(rows)
        print(f"Adapter diagnostics: {index}/{len(spec['cases'])} pairs", flush=True)
    summary = dict(
        status="completed",
        split=spec.get("split", "val"),
        pairs=len(spec["cases"]),
        repeats=spec["repeats"],
        **summarize_noise(all_rows),
        rows=all_rows,
    )
    save_json(output / "results.json", summary)
    return summary
