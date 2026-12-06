"""Explicit, archived removal of oracle from an inactive unseen campaign."""

import fcntl
import hashlib
import json
from pathlib import Path
import time
import zipfile

from experiments.runtime.provenance import fingerprint, snapshot
from wan_va.noise_inversion.diagnostics import verify_inputs
from wan_va.noise_inversion.records import read_json, save_json
from .submission import active

METHODS = ["icl", "control", "learned"]
AMENDMENT_FILES = {"experiments/noiseicl/cli.py", "experiments/noiseicl/methods.py"}


def drop_oracle(directory):
    """Retain all outcomes and freeze a three-method protocol before more runs."""
    directory = Path(directory).resolve()
    with (directory / ".submission.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = read_json(directory / "manifest.json")
        if manifest.get("stage") != "rollouts" or manifest.get("split") != "unseen":
            raise ValueError("Oracle removal supports unseen rollout campaigns only")
        for job in manifest["jobs"]:
            if job["kind"] != "evaluate" or set(job["methods"]) not in (
                {"icl", "control", "oracle", "learned"}, set(METHODS)
            ):
                raise ValueError("Unexpected campaign methods")
            for attempt in job.get("submissions", []):
                if attempt.get("status") == "submitting":
                    raise ValueError("Reconcile interrupted submissions first")
                if attempt.get("job_id") and active(attempt["job_id"]):
                    raise ValueError("Wait for or cancel queued/running campaign jobs before amendment")
        print("Checking frozen inputs and source provenance...", flush=True)
        verify_inputs(manifest.get("inputs", {}))
        with zipfile.ZipFile(directory / "source.zip") as source:
            previous = json.loads(source.read("source_hashes.json"))
        digest = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest()
        if digest != manifest["source_digest"]:
            raise ValueError("Original source archive does not match campaign provenance")
        _, current = fingerprint()
        changed = sorted(name for name in previous.keys() | current.keys()
                         if previous.get(name) != current.get(name))
        if set(changed) - AMENDMENT_FILES:
            raise ValueError(f"Unrelated source changes: {sorted(set(changed) - AMENDMENT_FILES)}")
        history = directory / "amendments" / str(time.time_ns())
        history.mkdir(parents=True)
        save_json(history / "manifest.json", manifest)
        new_digest = snapshot(history / "new_source.zip")
        (directory / "source.zip").rename(history / "source.zip")
        (history / "new_source.zip").replace(directory / "source.zip")
        manifest.setdefault("amendments", []).append(dict(
            reason="Omit oracle from remaining unseen runs to reduce compute; retain existing oracle outcomes.",
            archive=str(history), previous_source_digest=manifest["source_digest"],
            source_digest=new_digest, changed_files=changed, methods=METHODS,
        ))
        manifest["source_digest"] = new_digest
        for job in manifest["jobs"]:
            job["methods"] = list(METHODS)
            save_json(directory / "jobs" / job["name"] / "settings.json", job)
        manifest["protocol"] = manifest.get("protocol", "") + (
            " Three-method primary comparison: Gaussian, ICL, learned. "
            "Oracle omitted for compute after smoke; historical oracle results retained separately."
        )
        save_json(directory / "manifest.json", manifest)
    return dict(directory=str(directory), methods=METHODS, jobs=len(manifest["jobs"]),
                planned_primary_episodes=3 * len(manifest["jobs"]), archive=str(history))
