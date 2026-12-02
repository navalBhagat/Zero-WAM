"""Import matching completed pairs into an unsubmitted collection campaign."""

from collections import Counter
from copy import deepcopy
import errno
import fcntl
import math
import os
from pathlib import Path
import shutil
from uuid import uuid4

from wan_va.noise_inversion.dataset import split_violations
from wan_va.noise_inversion.tasks import UNSEEN_TASKS
from wan_va.noise_inversion.pair_provenance import (
    collection_protocol,
    verify_pair_provenance,
    verify_protocol,
)
from wan_va.noise_inversion.quality import check_pair_tensors
from wan_va.noise_inversion.records import file_sha256, read_json, save_json


def collection_manifest(directory):
    manifest = read_json(directory / "manifest.json", {})
    if manifest.get("stage") not in ("collect", "benchmark"):
        raise ValueError(f"Expected a collection campaign: {directory}")
    return manifest


def planned_pairs(manifest):
    result = {}
    for job in manifest["jobs"]:
        for pair in job.get("pairs", []):
            if Path(pair["id"]).name != pair["id"] or pair["id"] in (".", ".."):
                raise ValueError("Invalid planned pair directory name")
            if pair["id"] in result:
                raise ValueError(f"Duplicate planned pair ID: {pair['id']}")
            result[pair["id"]] = pair
    return result


def check_target_splits(target):
    contexts = {}
    for pair in target.values():
        path = pair["context"]
        if path not in contexts:
            if file_sha256(path) != pair["context_sha256"]:
                raise ValueError(f"Destination context changed: {path}")
            contexts[path] = read_json(path)
        context = contexts[path]
        if context["task"] in UNSEEN_TASKS or context["split"] != pair["split"]:
            raise ValueError(
                "Destination task/split differs from the planned collection"
            )
    errors = split_violations(list(contexts.values()))
    if errors:
        raise ValueError("; ".join(errors))


def check_pair(record_path, record, planned, manifest, checked_files):
    if record.get("id") != planned["id"] or record.get("seed") != planned["seed"]:
        raise ValueError(f"Pair ID/seed differs from plan: {record_path}")
    if record.get("fallback"):
        raise ValueError(f"Fallback noise is not a reusable target: {record_path}")
    if record.get("split") != planned["split"]:
        raise ValueError(f"Pair split differs from plan: {record_path}")
    expected = planned["context_sha256"]
    if (
        record.get("context_sha256") != expected
        or file_sha256(record["context"]) != expected
    ):
        raise ValueError(f"Context changed or differs from plan: {record_path}")
    context = read_json(record["context"])
    if context["split"] != planned["split"] or context["chunk"] != record["chunk"]:
        raise ValueError(f"Context split/chunk differs: {record_path}")
    error = record["reconstruction_error"]
    if (
        isinstance(error, bool)
        or not isinstance(error, (int, float))
        or not math.isfinite(error)
        or error < 0
    ):
        raise ValueError(f"Invalid reconstruction error: {record_path}")
    verify_pair_provenance(record_path, record, manifest)
    check_pair_tensors(record, context, checked_files)


def select_pairs(directory, manifest, sources):
    target = planned_pairs(manifest)
    check_target_splits(target)
    checked_files, selected, existing = set(), {}, set()
    counts = Counter()
    protocol = manifest.get("collection_protocol")
    for pair_id, pair in target.items():
        path = directory / "pairs" / pair_id / "record.json"
        record = read_json(path)
        if record is None:
            continue
        if record.get("status") != "completed":
            raise ValueError(
                f"Import requires a fresh campaign or completed imported pairs: {path}"
            )
        check_pair(path, record, pair, manifest, checked_files)
        protocol = protocol or collection_protocol(record)
        verify_protocol(record, protocol)
        existing.add(pair_id)
    for source in sources:
        source_manifest = collection_manifest(source)
        source_plan = planned_pairs(source_manifest)
        source_hash = file_sha256(source / "manifest.json")
        for path in sorted((source / "pairs").glob("*/record.json")):
            pair_id = path.parent.name
            if pair_id not in target:
                counts["outside_target"] += 1
                continue
            record = read_json(path)
            if record.get("status") != "completed" or record.get("fallback"):
                counts["unfinished_or_fallback"] += 1
                continue
            if pair_id in existing or pair_id in selected:
                counts["already_present_or_duplicate"] += 1
                continue
            if pair_id not in source_plan:
                raise ValueError(f"Source pair is not planned: {path}")
            check_pair(
                path, record, source_plan[pair_id], source_manifest, checked_files
            )
            wanted = target[pair_id]
            if any(
                record[key] != wanted[key]
                for key in ("id", "seed", "split", "context_sha256")
            ):
                raise ValueError(f"Source pair does not match destination: {path}")
            if file_sha256(wanted["context"]) != wanted["context_sha256"]:
                raise ValueError(f"Destination context changed: {wanted['context']}")
            protocol = protocol or collection_protocol(record)
            verify_protocol(record, protocol)
            selected[pair_id] = dict(
                record=record,
                path=path,
                source=source,
                source_manifest_sha256=source_hash,
                record_sha256=file_sha256(path),
                tensor_sha256=file_sha256(record["pair"]),
            )
    return selected, existing, protocol, dict(counts)


def update_job_summaries(directory, manifest, completed):
    for job in manifest["jobs"]:
        count = sum(pair["id"] in completed for pair in job["pairs"])
        save_json(
            directory / "jobs" / job["name"] / "summary.json",
            dict(
                status="completed" if count == len(job["pairs"]) else "pending",
                reused_pairs=count,
                planned_pairs=len(job["pairs"]),
            ),
        )


def import_pairs(directory, sources, apply=False, mode="copy"):
    directory = Path(directory).resolve()
    sources = [Path(source).resolve() for source in sources]
    if not sources or len(set(sources)) != len(sources) or directory in sources:
        raise ValueError("Use distinct source campaigns and a separate destination")
    if mode not in ("copy", "hardlink"):
        raise ValueError("Reuse mode must be copy or hardlink")
    with (directory / ".submission.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = collection_manifest(directory)
        if any(job.get("submissions") for job in manifest["jobs"]):
            raise ValueError("Import into a fresh campaign before submitting jobs")
        selected, existing, protocol, skipped = select_pairs(
            directory, manifest, sources
        )
        target = planned_pairs(manifest)
        summary = dict(
            mode=mode,
            applied=apply,
            reusable_pairs=len(selected),
            already_completed=len(existing),
            planned_pairs=len(target),
            skipped=skipped,
        )
        completed_after_import = existing | selected.keys()
        summary.update(
            remaining_pairs=len(target) - len(completed_after_import),
            reusable_gib=sum(
                Path(item["record"]["pair"]).stat().st_size
                for item in selected.values()
            )
            / 1024**3,
            completed_jobs_after_import=sum(
                all(pair["id"] in completed_after_import for pair in job["pairs"])
                for job in manifest["jobs"]
            ),
        )
        if not apply:
            return summary
        if not selected:
            update_job_summaries(directory, manifest, existing)
            return summary
        stage = directory / "imports" / uuid4().hex
        updated = deepcopy(manifest)
        updated.setdefault("imported_pairs", {})
        updated["collection_protocol"] = protocol
        for index, source in enumerate(sources):
            archive = stage / "sources" / str(index)
            archive.mkdir(parents=True)
            for name in ("manifest.json", "source.zip"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, archive / name)
            expected_hashes = {
                item["source_manifest_sha256"]
                for item in selected.values()
                if item["source"] == source
            }
            if expected_hashes and expected_hashes != {
                file_sha256(archive / "manifest.json")
            }:
                raise ValueError(
                    "Source manifest changed during import; retry when source submissions are idle"
                )
        # Stage all copies first. Commit the manifest before publishing completed
        # records, so an interruption can be resumed by running this command again.
        for pair_id, source in selected.items():
            destination = directory / "pairs" / pair_id
            if destination.exists():
                raise FileExistsError(
                    f"Destination pair directory already exists: {destination}"
                )
            record = deepcopy(source["record"])
            if file_sha256(source["path"]) != source["record_sha256"]:
                raise ValueError("Source pair record changed during import")
            temporary = stage / pair_id
            temporary.mkdir(parents=True)
            tensor = temporary / "pair.pt"
            if mode == "hardlink":
                try:
                    os.link(Path(record["pair"]).resolve(), tensor)
                except OSError as error:
                    if error.errno == errno.EXDEV:
                        raise ValueError(
                            "Hardlinks require the same filesystem; use --mode copy"
                        ) from error
                    raise
            else:
                shutil.copyfile(record["pair"], tensor)
            if file_sha256(tensor) != source["tensor_sha256"]:
                raise ValueError("Source tensors changed during import")
            original_record = stage / "source_records" / f"{pair_id}.json"
            original_record.parent.mkdir(exist_ok=True)
            shutil.copyfile(source["path"], original_record)
            if file_sha256(original_record) != source["record_sha256"]:
                raise ValueError("Source pair record changed during import")
            record.update(target[pair_id])
            record["pair"] = str(destination / "pair.pt")
            record["reused_from"] = dict(
                campaign=str(source["source"]),
                record=str(source["path"]),
                archived_record=str(original_record),
                record_sha256=source["record_sha256"],
                manifest_sha256=source["source_manifest_sha256"],
                mode=mode,
            )
            save_json(temporary / "record.json", record)
            updated["imported_pairs"][pair_id] = dict(
                source_digest=record["source_digest"],
                record_sha256=file_sha256(temporary / "record.json"),
                tensor_sha256=source["tensor_sha256"],
            )
        save_json(directory / "manifest.json", updated)
        for pair_id in selected:
            destination = directory / "pairs" / pair_id
            destination.parent.mkdir(exist_ok=True)
            (stage / pair_id).rename(destination)
        completed = existing | selected.keys()
        update_job_summaries(directory, updated, completed)
        save_json(stage / "receipt.json", summary)
        return summary
