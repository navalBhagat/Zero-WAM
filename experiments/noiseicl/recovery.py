"""Record a narrowly scoped rollout repair while retaining completed episodes."""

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

# These changes repair orchestration only. A model/sampler change needs a new campaign.
REPAIR_FILES = {
    "experiments/noiseicl/cli.py",
    "experiments/noiseicl/execution.py",
    "experiments/noiseicl/recovery.py",
    "experiments/runtime/scenes.py",
    "evaluation/robotwin/eval_policy_client_openpi.py",
}


def repair_rollouts(directory, hours=4, episode_timeout=7200):
    """Archive provenance, check inactive jobs, then enable repaired retries."""
    if hours <= 0 or hours * 60 != round(hours * 60):
        raise ValueError("Choose a positive whole-minute walltime")
    if episode_timeout <= 0 or episode_timeout >= hours * 3600:
        raise ValueError("Episode timeout must be positive and shorter than job walltime")
    directory = Path(directory).resolve()
    with (directory / ".submission.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = read_json(directory / "manifest.json")
        if manifest.get("stage") != "rollouts":
            raise ValueError("Repair supports standalone rollout campaigns only")
        for job in manifest["jobs"]:
            for attempt in job.get("submissions", []):
                if attempt.get("status") == "submitting":
                    raise ValueError("Reconcile interrupted submissions before repair")
                if attempt.get("job_id") and active(attempt["job_id"]):
                    raise ValueError("Wait for all campaign jobs to stop before repair")
        verify_inputs(manifest.get("inputs", {}))
        with zipfile.ZipFile(directory / "source.zip") as archive:
            previous = json.loads(archive.read("source_hashes.json"))
        digest = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest()
        if digest != manifest["source_digest"]:
            raise ValueError("Source archive does not match campaign provenance")
        _, current = fingerprint()
        changed = sorted(name for name in previous.keys() | current.keys()
                         if previous.get(name) != current.get(name))
        unexpected = set(changed) - REPAIR_FILES
        if unexpected:
            raise ValueError(f"Changes outside the rollout repair: {sorted(unexpected)}")
        history = directory / "recovery" / str(time.time_ns())
        history.mkdir(parents=True)
        save_json(history / "manifest.json", manifest)
        # Retain the old archive and every episode; replace only current provenance.
        new_digest = snapshot(history / "new_source.zip")
        (directory / "source.zip").rename(history / "source.zip")
        (history / "new_source.zip").replace(directory / "source.zip")
        manifest.setdefault("recoveries", []).append(dict(
            archive=str(history), previous_source_digest=manifest["source_digest"],
            source_digest=new_digest, changed_files=changed,
            note="Retained completed episodes; repaired scene reuse and client timeout.",
        ))
        manifest["source_digest"] = new_digest
        manifest["settings"]["hours"] = hours
        manifest["episode_timeout_seconds"] = episode_timeout
        save_json(directory / "manifest.json", manifest)
    return dict(directory=str(directory), changed_files=changed,
                hours=hours, episode_timeout_seconds=episode_timeout)
