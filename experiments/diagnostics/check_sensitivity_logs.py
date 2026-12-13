#!/usr/bin/env python3
"""Print incomplete sensitivity-job scheduler state and log tails; never submit."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,default=ROOT/'experiments/stages/18_icl_sensitivity/all_seen_sweep')
    a=p.parse_args(); c=a.campaign.resolve()
    m=json.loads((c/'manifest.json').read_text())
    cases={row['id']:row for row in m['diagnostics']['cases']}
    for j in m['jobs']:
        ids=j.get('cases',[])
        missing=[]
        for pid in ids:
            record=c/'replay'/pid/'record.json'
            if not record.is_file() or json.loads(record.read_text()).get('status')!='completed':
                missing.append(pid)
        if not missing: continue
        print('\n===',j['name'],f'{len(missing)}/{len(ids)} missing ===',flush=True)
        logs=set((c/'jobs'/j['name']).glob('slurm_*.out'))
        logs.update((c/'jobs'/j['name']/'diagnostics').glob('*.log'))
        for attempt in j.get('submissions',[]):
            jid=attempt.get('job_id')
            print('SUBMISSION',json.dumps(attempt),flush=True)
            if jid:
                r=subprocess.run(['squeue','--noheader','--jobs',str(jid),'--format=%i %T %M %l %R'],text=True,capture_output=True,timeout=30)
                print('SQUEUE:',r.stdout.strip() or '(no active entry)',r.stderr.strip(),flush=True)
            if attempt.get('array_map') and jid and '_' in str(jid):
                array,index=str(jid).split('_',1)
                logs.add(Path(attempt['array_map']).parent/f'slurm_{array}_{index}.out')
        for log in sorted(logs):
            if not log.is_file(): continue
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-16000))
                tail=stream.read().decode(errors='replace')
            print('\n---',log,'(last 45 lines) ---\n','\n'.join(tail.splitlines()[-45:]),flush=True)
        if missing:
            case=cases[missing[0]]
            print('First incomplete pair:',case['id'],'context:',case['context'],flush=True)
    print('\nRead-only inspection finished. No jobs submitted.')


if __name__=='__main__': main()
