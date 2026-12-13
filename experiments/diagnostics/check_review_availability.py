#!/usr/bin/env python3
"""Read-only inventory for sensitivity analysis and six selected test previews."""
import argparse
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
CASES={
 'typical_improvement_1':'a2902353fc8ed3903538d510',
 'typical_improvement_2':'227d728daa22b280d6abfac2',
 'typical_regression_1':'a01f20f0b67f2ade267a2a94',
 'typical_regression_2':'82799bee0f1bf8e34e1ef05f',
 'largest_regression_1':'bd51d8ec3cd451bf47de7086',
 'largest_regression_2':'2d2ecc5d5362f37685998186',
}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sensitivity',type=Path,help='Optional custom sensitivity campaign')
    a=p.parse_args()
    stages=ROOT/'experiments/stages'
    manifests=sorted((stages/'18_icl_sensitivity').rglob('manifest.json'))
    if a.sensitivity:
        manifests.append(a.sensitivity.resolve()/'manifest.json')
    print('=== Sensitivity campaigns ===')
    if not manifests: print('No manifest under experiments/stages/18_icl_sensitivity; pass --sensitivity PATH if stored elsewhere.')
    for path in sorted(set(manifests)):
        m=read(path)
        if m.get('stage')!='icl_sensitivity': continue
        spec=m['diagnostics']; directory=path.parent
        statuses=Counter(read(directory/'replay'/i/'record.json').get('status','missing') for i in spec['replay_ids'])
        print(json.dumps(dict(directory=str(directory),planned_pairs=len(spec['replay_ids']),statuses=dict(statuses),
            calibration=spec.get('sensitivity'),
            report_completed_pairs=read(directory/'analysis.json').get('completed_pairs'),
            available_reports=[n for n in ('analysis.json','sensitivity_pairs.csv','sensitivity_histories.csv','sensitivity_tasks.csv','sensitivity_curve.csv','sensitivity_sweep.png','sensitivity_sweep.svg') if (directory/n).is_file()]),indent=2))
        for job in m.get('jobs',[]):
            status=read(directory/'jobs'/job['name']/'summary.json')
            if status.get('status')!='completed':
                print('UNFINISHED JOB',job['name'],json.dumps(status)[:1500])
    print('=== Validation learned-strength source ===')
    val=stages/'16_val_strength/200m'
    print(json.dumps(dict(directory=str(val),available=[n for n in ('manifest.json','analysis.json','strength_pairs.csv','strength_tasks.csv') if (val/n).is_file()],
        completed_pairs=read(val/'analysis.json').get('completed_pairs')),indent=2))
    print('=== Selected test replay cases ===')
    replay=stages/'12_test_replay/200m'
    print('Campaign:',replay)
    for label,pid in CASES.items():
        folder=replay/'replay'/pid
        r=read(folder/'record.json')
        files={n: (folder/n).stat().st_size for n in ('record.json','videos.pt','comparison.png','comparison.mp4') if (folder/n).is_file()}
        print(json.dumps(dict(category=label,pair=pid,task=r.get('task'),chunk=r.get('chunk'),status=r.get('status','missing'),methods=list(r.get('metrics',{})),files_bytes=files)))
    print('=== Local VAE ===')
    print('Default checkpoint VAE exists:',(ROOT/'checkpoints/zero-wam-posttrain-robotwin/vae').is_dir())
    print('Read-only check complete. No jobs submitted or files modified.')


if __name__=='__main__': main()
