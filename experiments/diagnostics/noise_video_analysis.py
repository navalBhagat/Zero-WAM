#!/usr/bin/env python3
"""CPU-only analysis of noise accuracy versus future-video accuracy at full strength."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as stats


def read(path):
    return json.loads(path.read_text())


def load_pairs(campaign):
    manifest = read(campaign / 'manifest.json')
    if manifest.get('stage') != 'diagnostics':
        raise ValueError('Use a standard diagnose campaign (full-strength replay), not a strength sweep')
    spec = manifest['diagnostics']
    cases = {c['id']: c for c in spec['cases']}
    ids = spec['replay_ids']
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate planned replay IDs')
    path = campaign / 'noise_pairs.csv'
    if path.exists():
        with path.open() as stream:
            noise = list(csv.DictReader(stream))
    else:
        path = campaign / 'jobs/adapter_diagnostics/results.json'
        noise = read(path)['rows']
    correct = {}
    for row in noise:
        if row['condition'] == 'correct':
            if row['id'] in correct:
                raise ValueError('Duplicate correct-demo noise metrics: ' + row['id'])
            correct[row['id']] = row
    pairs = []
    for pid in ids:
        case = cases[pid]
        replay = read(campaign / 'replay' / pid / 'record.json')
        if replay.get('status') != 'completed':
            raise ValueError('Incomplete replay: ' + pid)
        n = correct[pid]
        for name, value in [('task', case['task']), ('context', case['context']),
                            ('chunk', case['chunk']), ('seed', case['record']['seed'])]:
            if str(n[name]) != str(value) or str(replay[name]) != str(value):
                raise ValueError(f'Noise/video identity mismatch: {pid}/{name}')
        row = dict(id=pid, task=case['task'], context=case['context'], chunk=int(case['chunk']),
                   seed=int(n['seed']), noise_gaussian=float(n['zero_residual_mse']),
                   noise_learned=float(n['noise_mse']),
                   video_gaussian=float(replay['metrics']['gaussian']['mse']),
                   video_learned=float(replay['metrics']['learned']['mse']))
        for key in ('noise_gaussian', 'noise_learned', 'video_gaussian', 'video_learned'):
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f'Invalid MSE: {pid}/{key}')
        pairs.append(row)
    if not pairs:
        raise ValueError('No replay pairs')
    return manifest, pairs, path


def histories(pairs):
    groups = defaultdict(list)
    for row in pairs:
        groups[row['task'], row['context'], row['chunk']].append(row)
    rows = []
    for (task, context, chunk), group in sorted(groups.items()):
        if len({r['seed'] for r in group}) != len(group):
            raise ValueError('Duplicate seed within history')
        row = dict(task=task, context=context, chunk=chunk,
                   stage='initial' if chunk == 0 else 'later', seeds=len(group),
                   pair_ids=','.join(r['id'] for r in group))
        for key in ('noise_gaussian', 'noise_learned', 'video_gaussian', 'video_learned'):
            row[key] = stats.mean(r[key] for r in group)
        for metric in ('noise', 'video'):
            baseline = row[metric + '_gaussian']
            gain = baseline - row[metric + '_learned']
            row[metric + '_improvement'] = gain
            row[metric + '_improvement_percent'] = 100 * gain / baseline if baseline else None
        row['video_excess'] = -row['video_improvement']
        rows.append(row)
    return rows


def correlation(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    mx, my = stats.mean(x), stats.mean(y)
    return sum((a-mx)*(b-my) for a,b in zip(x,y)) / math.sqrt(
        sum((a-mx)**2 for a in x) * sum((b-my)**2 for b in y))


def summarize(rows):
    counts = {t: sum(r['task'] == t for r in rows) for t in {r['task'] for r in rows}}
    # Each task contributes equally, even when history counts differ.
    weights = [1 / (len(counts) * counts[r['task']]) for r in rows]
    harm = sorted([max(0, r['video_excess']) * w for r,w in zip(rows, weights)], reverse=True)
    total = sum(harm)
    top = max(1, math.ceil(len(rows) * .1))
    return dict(histories=len(rows), tasks=len(counts),
        gaussian_video_macro_mse=sum(r['video_gaussian']*w for r,w in zip(rows,weights)),
        learned_video_macro_mse=sum(r['video_learned']*w for r,w in zip(rows,weights)),
        video_improvement_mean=stats.mean(r['video_improvement'] for r in rows),
        video_improvement_median=stats.median(r['video_improvement'] for r in rows),
        history_win_fraction=stats.mean(r['video_improvement'] > 0 for r in rows),
        noise_better_video_worse=sum(r['noise_improvement'] > 0 and r['video_improvement'] < 0 for r in rows),
        pearson_history_absolute_improvements=correlation(
            [r['noise_improvement'] for r in rows], [r['video_improvement'] for r in rows]),
        weighted_positive_video_excess=total,
        weighted_net_video_excess=sum(r['video_excess']*w for r,w in zip(rows,weights)),
        worst_history_share_of_positive_excess=harm[0]/total if total else None,
        top_10_percent_histories_count=top,
        top_10_percent_share_of_positive_excess=sum(harm[:top])/total if total else None)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def plots(output, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    for task in sorted({r['task'] for r in rows}):
        group = [r for r in rows if r['task'] == task]
        ax.scatter([r['noise_improvement'] for r in group], [r['video_improvement'] for r in group], label=task, s=35)
    ax.axhline(0, color='gray', lw=.8); ax.axvline(0, color='gray', lw=.8)
    ax.set(xlabel='Noise MSE improvement (Gaussian − learned)', ylabel='Video latent MSE improvement (Gaussian − learned)',
           title='Does improved noise predict improved video?\nOne point per history; seeds averaged')
    ax.legend(fontsize=7, loc='best'); fig.tight_layout()
    for ext in ('png', 'svg'): fig.savefig(output / ('noise_video_scatter.' + ext), dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    values = sorted(r['video_excess'] for r in rows)
    axes[0].plot(range(1,len(values)+1), values, marker='.', lw=1)
    axes[0].axhline(0, color='gray', lw=.8)
    axes[0].set(xlabel='Histories ranked by video excess', ylabel='Learned − Gaussian video MSE', title='Absolute video regressions and gains')
    counts = {t: sum(r['task']==t for r in rows) for t in {r['task'] for r in rows}}
    harm = sorted([max(0,r['video_excess']) / counts[r['task']] for r in rows], reverse=True)
    total = sum(harm)
    if total:
        cumulative = [sum(harm[:i])/total for i in range(len(harm)+1)]
        axes[1].plot(range(len(cumulative)), cumulative)
    axes[1].set(xlabel='Number of worst histories', ylabel='Share of positive excess MSE', ylim=(0,1.02), title='Concentration of harm (equal-task weights)')
    fig.tight_layout()
    for ext in ('png', 'svg'): fig.savefig(output / ('regression_tail.' + ext), dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='Fresh output directory')
    a = p.parse_args()
    campaign = a.campaign.resolve()
    manifest, pairs, noise_path = load_pairs(campaign)
    rows = histories(pairs)
    a.output.mkdir(parents=True, exist_ok=False)
    write_csv(a.output / 'matched_pairs.csv', pairs)
    write_csv(a.output / 'histories.csv', rows)
    write_csv(a.output / 'worst_histories.csv', sorted(rows, key=lambda r:r['video_excess'], reverse=True))
    tasks = [dict(task=t, **summarize([r for r in rows if r['task']==t])) for t in sorted({r['task'] for r in rows})]
    write_csv(a.output / 'tasks.csv', tasks)
    stages = [dict(stage=s, **summarize([r for r in rows if r['stage']==s])) for s in ('initial','later') if any(r['stage']==s for r in rows)]
    write_csv(a.output / 'stages.csv', stages)
    summary = dict(campaign=str(campaign), split=manifest['diagnostics'].get('split','val'),
        correction_strength=1, matched_replay_pairs=len(pairs), **summarize(rows),
        manifest_sha256=hashlib.sha256((campaign/'manifest.json').read_bytes()).hexdigest(),
        noise_metrics_source=str(noise_path),
        notes=['Positive improvement means lower MSE than Gaussian.',
               'All planned replay pairs must complete and match noise identities; no cases dropped.',
               'Scatter/correlation use histories equally; macro MSE and harm shares weight tasks equally.',
               'Harm shares use positive excess, not net excess; no outliers are removed.',
               'Histories can share trajectories/demos. Correlation is descriptive, not causal or a significance test.',
               'Full-strength recorded test replay is separate from half-strength unseen live evaluation.'])
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    plots(a.output,rows)
    print(json.dumps(summary,indent=2,allow_nan=False))
    print('Saved tables and PNG/SVG plots:',a.output)


if __name__ == '__main__':
    main()
