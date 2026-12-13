#!/usr/bin/env python3
"""Freeze six descriptive examples from history-level test metrics, before viewing."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def select(histories, pairs):
    key = lambda r: (r['task'], r['context'], int(r['chunk']))
    gain = lambda r: float(r['video_improvement'])
    wins = [r for r in histories if gain(r) > 0]
    losses = [r for r in histories if gain(r) < 0]
    if len(wins) < 2 or len(losses) < 4:
        raise ValueError('Need two winning and four losing histories for six distinct examples')
    if len({key(r) for r in histories}) != len(histories):
        raise ValueError('Duplicate histories')
    selected, used = [], set()
    # Reserve extreme losses first so typical examples cannot duplicate them.
    for i, row in enumerate(sorted(losses, key=lambda r:(gain(r),key(r)))[:2], 1):
        selected.append((f'largest_regression_{i}',row)); used.add(key(row))
    for label, group in [('typical_improvement', wins), ('typical_regression', losses)]:
        median = statistics.median(gain(r) for r in group)
        candidates = sorted(group,key=lambda r:(abs(gain(r)-median),key(r)))
        chosen = [r for r in candidates if key(r) not in used][:2]
        for i,row in enumerate(chosen,1):
            selected.append((f'{label}_{i}',row)); used.add(key(row))
    result=[]
    for label, row in selected:
        available = [p for p in pairs if key(p)==key(row)]
        expected = set(row['pair_ids'].split(','))
        if {p['id'] for p in available} != expected:
            raise ValueError('History and pair tables disagree')
        # Fixed representative seed closest to this history's mean video improvement.
        representative=min(available,key=lambda p:(abs(
            float(p['video_gaussian'])-float(p['video_learned'])-gain(row)),int(p['seed']),p['id']))
        result.append(dict(category=label,task=row['task'],context=row['context'],chunk=int(row['chunk']),
            stage=row['stage'],history_seeds=int(row['seeds']),
            history_video_improvement=gain(row),
            history_noise_improvement=float(row['noise_improvement']),
            representative_pair=representative['id'],seed=int(representative['seed']),
            representative_video_improvement=float(representative['video_gaussian'])-float(representative['video_learned']),
            all_pair_ids=sorted(expected)))
    return sorted(result,key=lambda r:({'typical_improvement':0,'typical_regression':1,'largest_regression':2}[r['category'].rsplit('_',1)[0]],r['category']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    histories_path=a.analysis/'histories.csv'; pairs_path=a.analysis/'matched_pairs.csv'
    cases=select(load(histories_path),load(pairs_path))
    a.output.mkdir(parents=True,exist_ok=False)
    document=dict(selection_rule='Two histories closest to the median improvement among wins; two closest to median among losses excluding reserved two largest absolute-MSE regressions. Ties by task/context/chunk. Reserve extremes first. Representative seed closest to history mean video improvement; ties by numeric seed then pair ID. No choices depend on visual appearance.',
        correction_strength=1, split='test',
        input_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (histories_path,pairs_path)},cases=cases)
    (a.output/'selection.json').write_text(json.dumps(document,indent=2)+'\n')
    lines=['# Fixed visual review cases','',document['selection_rule'],'',
        'Compare teacher, Gaussian, oracle, learned, same-task swap and wrong-task swap when saved. These are illustrative cases, not a population success estimate. Representative seeds do not replace history averages.','']
    for row in cases:
        lines += [f"## {row['category']}: {row['task']}, chunk {row['chunk']}",'',
            f"Pair: `{row['representative_pair']}`; seed: `{row['seed']}`.",
            f"History video improvement: {row['history_video_improvement']:.6g}; noise improvement: {row['history_noise_improvement']:.6g}.",'',
            'Observations to record: object/arm motion, placement, static or implausible futures, camera consistency, oracle versus learned, and demo-swap effects. Separate visible evidence from explanations.','']
    (a.output/'review.md').write_text('\n'.join(lines)+'\n')
    for r in cases: print(r['category'],r['task'],'chunk',r['chunk'],r['representative_pair'])
    print('Saved:',a.output)


if __name__=='__main__': main()
