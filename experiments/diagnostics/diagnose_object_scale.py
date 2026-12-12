#!/usr/bin/env python3
"""Collect small object-scale failure evidence; optionally submit ONE existing retry."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, default=ROOT / 'experiments/stages/17_unseen_multiseed/200m')
    p.add_argument('--output', type=Path)
    p.add_argument('--retry-one', action='store_true', help='Submit at most one incomplete object-scale job; never change source hashes')
    a = p.parse_args()
    campaign = a.campaign.resolve()
    manifest = json.loads((campaign / 'manifest.json').read_text())
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = (a.output or ROOT / 'experiments/stages/object_scale_diagnostics' / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    jobs = [j for j in manifest['jobs'] if j.get('task') == 'place_object_scale']
    if not jobs:
        raise SystemExit('No object-scale jobs in this manifest')
    report = []
    candidates = {campaign / 'manifest.json', campaign / 'source.zip'}
    for job in jobs:
        root = campaign / 'jobs' / job['name']
        summary = root / 'summary.json'
        data = json.loads(summary.read_text()) if summary.exists() else {}
        report.append({'job': job['name'], 'status': data.get('status', 'missing'),
                       'methods': data.get('methods', {}), 'submissions': job.get('submissions', [])})
        candidates.update(root.rglob('*.log'))
        candidates.update(root.rglob('*.out'))
        candidates.update(root.rglob('*.json'))
    trial = campaign / 'trials/place_object_scale'
    for pattern in ('*.log', '*.json', '*.jsonl', '*.out'):
        candidates.update(trial.rglob(pattern))
    # Array logs sit outside jobs/. Include logs only for recorded array attempts.
    for job in jobs:
        for attempt in job.get('submissions', []):
            if attempt.get('array_map'):
                folder = Path(attempt['array_map']).parent
                candidates.add(Path(attempt['array_map']))
                identifier = str(attempt.get('job_id', ''))
                if '_' in identifier:
                    array, index = identifier.split('_', 1)
                    candidates.add(folder / f'slurm_{array}_{index}.out')
    for command in (['git', 'rev-parse', 'HEAD'], ['git', 'status', '--short'],
                    ['squeue', '--me', '--format=%.24i %.12T %.40j %.12M %.12l']):
        try:
            r = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)
            report.append({'command': command, 'returncode': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr})
        except (OSError, subprocess.TimeoutExpired) as e:
            report.append({'command': command, 'error': str(e)})
    signatures = []
    with zipfile.ZipFile(output / 'evidence.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(candidates):
            if not path.is_file() or path.name == 'source.zip':
                continue
            try:
                relative = path.relative_to(campaign)
            except ValueError:
                continue
            # Bound log storage; retain the tail containing the usual traceback.
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size - 256 * 1024))
                content = stream.read()
            archive.writestr(str(relative), content)
            if path.suffix in ('.log', '.out'):
                lines = content.decode(errors='replace').splitlines()
                hits = [i for i, line in enumerate(lines) if any(s in line.lower() for s in
                        ('traceback', 'error', 'exception', 'timed out', 'timeout', 'killed', 'segmentation', 'no longer feasible'))]
                selected = set()
                for i in hits:
                    selected.update(range(max(0, i-3), min(len(lines), i+12)))
                if selected:
                    signatures.append('\n### ' + str(relative) + '\n' + '\n'.join(lines[i] for i in sorted(selected)))
    (output / 'status.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'errors.txt').write_text('\n'.join(signatures) or 'No error signatures found; inspect evidence.zip log tails.\n')
    print(f'Evidence saved: {output}', flush=True)
    print((output / 'errors.txt').read_text()[-16000:], flush=True)
    if not a.retry_one:
        return
    from experiments.noiseicl.submission import active, submit
    from experiments.runtime.provenance import fingerprint
    if fingerprint()[0] != manifest['source_digest']:
        raise SystemExit('STOP: source differs from frozen campaign. Evidence collected; no retry submitted. Do not overwrite source_digest.')
    # Require campaign inactivity, and ensure the existing submitter cannot select another task.
    eligible = []
    for job in manifest['jobs']:
        for attempt in job.get('submissions', []):
            if attempt.get('status') == 'submitting':
                raise SystemExit('STOP: interrupted submission needs reconciliation')
            if attempt.get('job_id') and active(attempt['job_id']):
                raise SystemExit('STOP: campaign has queued/running jobs')
        summary = campaign / 'jobs' / job['name'] / 'summary.json'
        status = json.loads(summary.read_text()).get('status') if summary.exists() else None
        if status != 'completed':
            eligible.append(job)
    if not eligible or eligible[0].get('task') != 'place_object_scale':
        raise SystemExit('STOP: first eligible job is not object-scale, or nothing remains')
    if manifest.get('episode_timeout_seconds', 7200) >= manifest['settings']['hours'] * 3600:
        raise SystemExit('STOP: episode timeout is not shorter than allocation')
    print('Retrying ONE job:', eligible[0]['name'], flush=True)
    ids = submit(campaign, limit=1, retry=True, max_concurrent=1)
    (output / 'retry.json').write_text(json.dumps({'job': eligible[0]['name'], 'ids': ids}, indent=2) + '\n')
    print('Submitted:', ids, flush=True)
    print('After completion, rerun this script WITHOUT --retry-one to collect fresh logs.')


if __name__ == '__main__':
    main()
