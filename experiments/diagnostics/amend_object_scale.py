#!/usr/bin/env python3
"""Archive reviewed sensitivity-only source drift and the external object-scale fix."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Exact current contents reviewed alongside the frozen-to-current diffs.
REVIEWED = {'experiments/noiseicl/cli.py': '41d22546e08ed15e200890e5e0979e59ef27b96a4be3a9065faa1354f2c2f3d9', 'experiments/noiseicl/execution.py': 'b2ae08ee80ccda007a127f3981a99853c06f5f80352091dcd08e160da818bc8c', 'experiments/noiseicl/reporting.py': 'f5ce14b9a8f4bdcdb7c9135c0daee93111bf52dde8265fced19850278e8dd60a', 'experiments/noiseicl/sensitivity.py': 'cb9c46911a0064b9ca6534ae0f86422e39511ce333230571d7d2ecc988214fb1', 'experiments/noiseicl/sensitivity_plot.py': '1dde62f1f11a3db7a75919a32ad34e2a7158f698ee843e26632dc0ac7c6e1918', 'wan_va/noise_inversion/replay.py': '7517d47cd0c9288f8e6cfbced780fd986fa4492381a32d26476ed69107a3a08d', 'wan_va/noise_inversion/replay_preview.py': 'f862eae96019a4e2320284809518c20365fe2d4541843038f20007c20d59af18', 'wan_va/noise_inversion/sensitivity.py': '7b2ed6240a70afdf811a11f3a1f5f277f7bf778814bff98074bc0c98c5b9b148'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, default=ROOT / 'experiments/stages/17_unseen_multiseed/200m')
    p.add_argument('--robotwin-root', type=Path, required=True)
    p.add_argument('--apply', action='store_true', help='Default only checks; never submits jobs')
    a = p.parse_args()
    from experiments.runtime.provenance import fingerprint, snapshot
    from experiments.noiseicl.submission import active
    from wan_va.noise_inversion.diagnostics import verify_inputs
    from wan_va.noise_inversion.records import save_json
    c = a.campaign.resolve()
    with (c / '.submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        m = json.loads((c / 'manifest.json').read_text())
        if m.get('stage') != 'rollouts' or m.get('split') != 'unseen':
            raise ValueError('Expected the unseen rollout campaign')
        for j in m['jobs']:
            for attempt in j.get('submissions', []):
                if attempt.get('status') == 'submitting':
                    raise ValueError('Reconcile interrupted submissions first')
                if attempt.get('job_id') and active(attempt['job_id']):
                    raise ValueError('Wait for queued/running campaign jobs to stop')
        verify_inputs(m.get('inputs', {}))
        with zipfile.ZipFile(c / 'source.zip') as archive:
            old = json.loads(archive.read('source_hashes.json'))
            for name, value in old.items():
                if hashlib.sha256(archive.read(name)).hexdigest() != value:
                    raise ValueError(f'Corrupt archived source: {name}')
        if hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest() != m['source_digest']:
            raise ValueError('Archived source does not match manifest')
        digest, current = fingerprint()
        changed = sorted(n for n in old.keys() | current.keys() if old.get(n) != current.get(n))
        if not changed:
            print('Source already matches; no amendment needed. No jobs submitted.')
            return
        if set(changed) != set(REVIEWED):
            raise ValueError(f'Unexpected source difference set: {changed}')
        for name, expected in REVIEWED.items():
            if current.get(name) != expected:
                raise ValueError(f'File differs from reviewed content: {name}')
        task = a.robotwin_root.resolve() / 'envs/place_object_scale.py'
        receipts = sorted(task.parent.glob(task.name + '.arm-setup-*.json'))
        if not receipts:
            raise ValueError('Missing external RoboTwin patch receipt')
        receipt_path = receipts[-1]
        receipt = json.loads(receipt_path.read_text())
        backup = Path(receipt['backup'])
        if receipt['after_sha256'] != sha(task) or receipt['before_sha256'] != sha(backup):
            raise ValueError('RoboTwin source/backup does not match patch receipt')
        sys.path.insert(0, str(Path(__file__).parent))
        from patch_object_scale import transform
        if transform(backup.read_text()) != task.read_text():
            raise ValueError('External patch differs from reviewed setup-only change')
        print('Validated reviewed files:', *changed, sep='\n  ')
        print('Validated external setup patch:', task)
        if not a.apply:
            print('Checks passed. Add --apply to archive and amend. No jobs submitted.')
            return
        history = c / 'amendments' / ('object_scale_' + str(time.time_ns()))
        history.mkdir(parents=True)
        shutil.copy2(c / 'manifest.json', history / 'manifest.json')
        shutil.copy2(c / 'source.zip', history / 'source.zip')
        shutil.copy2(receipt_path, history / 'robotwin_patch.json')
        shutil.copy2(backup, history / 'place_object_scale.before.py')
        shutil.copy2(task, history / 'place_object_scale.after.py')
        new_digest = snapshot(history / 'new_source.zip')
        if new_digest != digest:
            raise ValueError('Source changed during amendment; original campaign left intact')
        amendment = dict(reason='Reviewed sensitivity/replay-only additions; live evaluation unchanged. External RoboTwin arm initialization repaired.',
            archive=str(history), previous_source_digest=m['source_digest'],
            source_digest=new_digest, changed_files=changed, robotwin_patch=receipt,
            completed_episodes_preserved=True)
        save_json(history / 'amendment.json', amendment)
        shutil.copy2(history / 'new_source.zip', c / 'source.zip')
        m.setdefault('amendments', []).append(amendment)
        m['source_digest'] = new_digest
        save_json(c / 'manifest.json', m)
        print('Amendment recorded:', history)
        print('All episodes and submissions retained. No jobs submitted.')


if __name__ == '__main__':
    main()
