"""Run a job against a live server, with durable outcomes and explicit retries."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from experiments.io import read_json
from experiments.runtime.records import read_episode, save_json
from experiments.paths import ROOT


def archive(directory):
    if directory.exists():
        target = directory.parent / "attempts" / f"{directory.name}_{time.time_ns()}"
        target.parent.mkdir(parents=True, exist_ok=True)
        directory.rename(target)


def evaluate(campaign, manifest, job):
    from wan_va.noise_inversion.diagnostics import verify_inputs

    verify_inputs(manifest.get("inputs", {}))
    settings = manifest["settings"]
    sampling_seed = job.get("sampling_seed", settings["sampling_seed"])
    trial = (
        campaign
        / "trials"
        / job["task"]
        / f"scene_{job['scene']}_noise_{sampling_seed}"
    )
    trial.mkdir(parents=True, exist_ok=True)
    outcomes = {}
    with (trial / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seeds = job.get(
            "reserved_scenes",
            list(
                range(
                    settings["scene_start"],
                    settings["scene_start"] + settings["scene_count"],
                )
            ),
        )
        accepted = None
        instruction = None
        reference = None
        for method in job["methods"]:
            is_icl = method in ("icl", "icl_plus", "icl_minus")
            policy_perturbation = None
            if manifest.get("stage") == "policy_sensitivity_rollouts":
                policy_perturbation = dict(
                    rms=manifest["perturbation_rms"], seed=manifest["perturbation_seed"],
                    sign={"icl": 0, "icl_plus": 1, "icl_minus": -1}[method],
                    key=f"{job['task']}:{job['scene']}:{sampling_seed}")
            directory = trial / method
            try:
                episode = read_episode(directory)
            except (OSError, ValueError, KeyError):
                if method in job.get("reused_controls", {}):
                    raise ValueError(f"Reused control is missing or invalid: {directory}")
                archive(directory)
                directory.mkdir(parents=True)
                env = dict(
                    os.environ,
                    NOISE_METHOD="icl" if is_icl else "learned" if method == "learned_shuffled" else method,
                    NOISE_OUTPUT=str(directory / "noise"),
                    TEST_NUM="1",
                    EPISODE_OFFSET="0",
                    START_SEED=str(job["scene"]),
                    SEED="0",
                    SAMPLING_SEED=str(sampling_seed),
                    ICL_SEED="0",
                    NOISE_CORRECTION_SCALE=str(manifest.get("correction_scale", 1.0)),
                    USE_ICL="1",
                    USE_TEXT="1" if is_icl else "0",
                    TEXT_GUIDANCE_SCALE="1",
                    ICL_GUIDANCE_SCALE="5",
                    NOISE_INVERSION_SCENE_REGISTRY=str(trial.parent / "scenes.json"),
                    NOISE_INVERSION_RESERVED_SCENES=",".join(map(str, seeds)),
                    NOISE_INVERSION_MAX_SCENE_ATTEMPTS="20",
                    NOISE_INVERSION_STEP_TIMEOUT="90",
                )
                env.pop("NOISE_POLICY_PERTURBATION", None)
                if policy_perturbation is not None:
                    env["NOISE_POLICY_PERTURBATION"] = json.dumps(policy_perturbation)
                env.pop("NOISE_FIXED_SCENES", None)
                if manifest.get("fixed_scenes"):
                    env["NOISE_FIXED_SCENES"] = "1"
                env.pop("NOISE_REFERENCE_EPISODE", None)
                if reference is not None:
                    env["NOISE_REFERENCE_EPISODE"] = str(reference.resolve())
                if instruction is not None:
                    env["NOISE_INSTRUCTION"] = instruction
                if job.get("demo_latent"):
                    env["NOISE_DEMO_LATENT"] = job["demo_latent"]
                if method == "learned_shuffled":
                    env["NOISE_SHUFFLE_DEMO"] = "1"
                    if job.get("shuffled_demo_latent"):
                        env["NOISE_DEMO_LATENT"] = job["shuffled_demo_latent"]
                else:
                    env.pop("NOISE_SHUFFLE_DEMO", None)
                if method in ("learned", "learned_shuffled"):
                    env["NOISE_ADAPTER"] = str(
                        manifest.get("adapter", campaign / "jobs/train/adapter.pt")
                    )
                try:
                    with (directory / "client.log").open("w") as log:
                        subprocess.run(
                            [
                                "bash",
                                str(ROOT / "evaluation/robotwin/launch_client.sh"),
                                str(directory),
                                job["task"],
                            ],
                            cwd=ROOT,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                            timeout=manifest.get("episode_timeout_seconds", 7200),
                        )
                    episode = read_episode(directory)
                except Exception as error:
                    outcomes[method] = dict(status="incomplete", error=str(error))
                    break
            if accepted is None:
                reference = directory
                accepted, instruction = (
                    episode["simulator_seed"],
                    episode["task_instruction"],
                )
            if (episode["simulator_seed"], episode["task_instruction"]) != (
                accepted,
                instruction,
            ):
                raise ValueError(
                    "Comparison methods do not share the same scene/instruction"
                )
            metadata = episode["server"]
            expected_method = "icl" if is_icl else "learned" if method == "learned_shuffled" else method
            if (
                metadata.get("noise_method") != expected_method
                or metadata["use_text"] != is_icl
                or metadata.get("cached_caption_used", False) != is_icl
                or metadata.get("model_text") != ""
                or metadata.get("target_text_source") != "empty"
            ):
                raise ValueError("Unexpected method/caption/instruction conditioning")
            if not is_icl and metadata["use_icl"]:
                raise ValueError("Student received ICL context")
            if policy_perturbation is not None and (
                not metadata["use_icl"] or metadata.get("policy_perturbation") != policy_perturbation
            ):
                raise ValueError("Unexpected policy perturbation or missing ICL")
            if method == "learned" and job.get("reference_sampler"):
                if any(metadata.get(key) != value
                       for key, value in job["reference_sampler"].items()):
                    raise ValueError("Learned rerun sampler differs from reused controls")
            records = [
                json.loads(line)
                for line in (directory / "noise/chunks.jsonl").read_text().splitlines()
            ]
            if method.startswith("learned") and any(
                row.get("correction_scale", 1.0)
                != manifest.get("correction_scale", 1.0)
                for row in records
            ):
                raise ValueError("Rollout correction scale differs from campaign")
            errors = [
                row["reconstruction_error"]
                for row in records
                if row["reconstruction_error"] is not None
            ]
            if len(records) != episode["rollout_chunks"]:
                raise ValueError("Chunk diagnostics do not cover the completed rollout")
            if policy_perturbation is not None:
                from .policy_sensitivity import validate_live_chunks
                validate_live_chunks(records, policy_perturbation)
            outcomes[method] = dict(
                status="completed",
                success=episode["success"],
                chunks=len(records),
                actions=episode.get("simulator_action_count"),
                mean_reconstruction_error=sum(errors) / len(errors) if errors else None,
                max_reconstruction_error=max(errors) if errors else None,
                fallback=any(row.get("fallback", False) for row in records),
                mean_chunk_seconds=(
                    sum(row["seconds"] for row in records) / len(records)
                    if records and all("seconds" in row for row in records)
                    else None
                ),
                correction_scale=(
                    manifest.get("correction_scale", 1.0)
                    if method.startswith("learned")
                    else None
                ),
            )
            if method in job.get("reused_controls", {}):
                outcomes[method]["reused_from"] = job["reused_controls"][method]
            save_json(
                trial / "summary.json",
                dict(task=job["task"], scene=accepted, methods=outcomes),
            )
        complete = all(
            outcomes.get(method, {}).get("status") == "completed"
            for method in job["methods"]
        )
        summary = dict(
            status="completed" if complete else "incomplete",
            task=job["task"],
            scene=accepted,
            task_instruction=instruction,
            sampling_seed=sampling_seed,
            methods=outcomes,
        )
        save_json(trial / "summary.json", summary)
        return summary


def collect(
    campaign, job, client, source_digest, cache_mib=1024, expected_protocol=None
):
    from evaluation.robotwin.watchdog import guarded_call

    os.environ["NOISE_INVERSION_STEP_TIMEOUT"] = os.environ.get(
        "NOISE_RPC_TIMEOUT", "900"
    )
    outcomes = []
    for pair in job["pairs"]:
        directory = campaign / "pairs" / pair["id"]
        record_path = directory / "record.json"
        if read_json(record_path, {}).get("status") == "completed":
            outcomes.append(read_json(record_path))
            continue
        archive(directory)
        directory.mkdir(parents=True)
        try:
            if (
                hashlib.sha256(Path(pair["context"]).read_bytes()).hexdigest()
                != pair["context_sha256"]
            ):
                raise ValueError("Recorded context changed after planning")
            result = guarded_call(
                f"collect {pair['id']}",
                client.infer,
                dict(
                    collect_context=pair["context"],
                    collection_cache_mib=cache_mib,
                    output=str(directory),
                    seed=pair["seed"],
                ),
            )["pair"]
            if expected_protocol is not None:
                from wan_va.noise_inversion.pair_provenance import verify_protocol

                verify_protocol(result, expected_protocol)
            row = dict(
                pair,
                **{key: value for key, value in result.items() if key not in pair},
                status="completed",
                source_digest=source_digest,
            )
        except Exception as error:
            row = dict(pair, status="incomplete", error=str(error))
        save_json(record_path, row)
        outcomes.append(row)
        if row["status"] != "completed":
            break
    return dict(
        status=(
            "completed"
            if all(row["status"] == "completed" for row in outcomes)
            else "incomplete"
        ),
        pairs=outcomes,
    )


def run_replay_job(campaign, spec, job, client):
    from wan_va.noise_inversion.diagnostics import prediction_record, verify_inputs
    from evaluation.robotwin.watchdog import guarded_call

    verify_inputs(
        {
            path: spec["inputs"][path]
            for path in (
                spec["checkpoint"],
                str(Path(spec["dataset"]) / "manifest.json"),
            )
        }
    )
    verify_inputs(spec.get("reference_inputs", {}))
    os.environ["NOISE_INVERSION_STEP_TIMEOUT"] = os.environ.get(
        "NOISE_RPC_TIMEOUT", "900"
    )
    chosen = {case["id"]: case for case in spec["cases"]}
    outcomes = []
    for pair_id in job["cases"]:
        case = chosen[pair_id]
        prediction = prediction_record(
            Path(
                spec.get("prediction_directory", campaign / "jobs/adapter_diagnostics")
            ),
            case,
            spec["inputs"][spec["checkpoint"]],
        )
        request = dict(
            replay_case=case,
            prediction=prediction["prediction"],
            prediction_sha256=prediction["prediction_sha256"],
            output=str(campaign / "replay" / pair_id),
            preview=pair_id in spec["preview_ids"],
            oracle_atol=spec["oracle_atol"],
            oracle_rtol=spec["oracle_rtol"],
        )
        if "scales" in spec:
            request.update(
                scales=spec["scales"],
                reference_metrics=spec.get("reference_metrics", {}).get(pair_id, {}),
            )
        if "sensitivity" in spec:
            request["sensitivity"] = spec["sensitivity"]
        result = guarded_call(f"replay {pair_id}", client.infer, request)["replay"]
        outcomes.append(result)
        print(
            f"{job['task']} replay: {len(outcomes)}/{len(job['cases'])} pairs",
            flush=True,
        )
    return dict(
        status="completed", task=job["task"], pairs=len(outcomes), results=outcomes
    )


def execute(campaign, name):
    from experiments.runtime.provenance import fingerprint

    campaign = Path(campaign).resolve()
    manifest = read_json(campaign / "manifest.json")
    if manifest["source_digest"] != fingerprint()[0]:
        raise ValueError("Runtime differs from the planned snapshot")
    job = next(row for row in manifest["jobs"] if row["name"] == name)
    output = campaign / "jobs" / name
    started = time.perf_counter()
    if job["kind"] == "evaluate":
        summary = evaluate(campaign, manifest, job)
    elif job["kind"] == "collect":
        from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy

        summary = collect(
            campaign,
            job,
            WebsocketClientPolicy(host="127.0.0.1", port=int(os.environ["PORT"])),
            manifest["source_digest"],
            cache_mib=manifest["settings"].get("collection_cache_mib", 1024),
            expected_protocol=manifest.get("collection_protocol"),
        )
    elif job["kind"] == "adapter_diagnostics":
        from wan_va.noise_inversion.diagnostics import run_adapter_diagnostics

        result = run_adapter_diagnostics(manifest["diagnostics"], output)
        summary = {key: value for key, value in result.items() if key != "rows"}
    elif job["kind"] == "replay":
        from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy

        summary = run_replay_job(
            campaign,
            manifest["diagnostics"],
            job,
            WebsocketClientPolicy(host="127.0.0.1", port=int(os.environ["PORT"])),
        )
    elif job["kind"] == "action_sensitivity":
        from .policy_sensitivity import run_action_job
        summary = run_action_job(campaign, manifest, job)
    elif job["kind"] == "train":
        from wan_va.noise_inversion.training import train

        summary = train(Path(job["dataset"]), output, manifest["settings"])
    else:
        raise ValueError(f"Unknown job kind: {job['kind']}")
    summary["seconds"] = time.perf_counter() - started
    save_json(output / "summary.json", summary)
    if summary["status"] != "completed":
        raise RuntimeError("Job has incomplete results; inspect summary.json")
