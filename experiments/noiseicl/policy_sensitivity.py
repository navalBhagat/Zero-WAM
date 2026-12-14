"""Plan/run/report action and live ICL sensitivity with no inversion or adapter."""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import random
import statistics as stats

from experiments.io import read_json, write_csv
from experiments.runtime.provenance import snapshot
from experiments.runtime.records import read_episode
from wan_va.noise_inversion.records import file_sha256, save_json

METHODS = ['icl', 'icl_plus', 'icl_minus']
TASKS = ['adjust_bottle', 'beat_block_hammer', 'blocks_ranking_rgb', 'blocks_ranking_size',
         'click_alarmclock', 'click_bell', 'dump_bin_bigbin', 'grab_roller',
         'handover_block', 'handover_mic']


def source_protocol(source):
    source = Path(source).resolve()
    m = read_json(source / 'manifest.json')
    if m.get('stage') != 'icl_sensitivity' or m['diagnostics'].get('split') != 'val':
        raise ValueError('Use the completed validation ICL sensitivity sweep')
    spec = m['diagnostics']
    for pid in spec['replay_ids']:
        if read_json(source/'replay'/pid/'record.json', {}).get('status') != 'completed':
            raise ValueError('Finish original sweep first: ' + pid)
    settings = spec['sensitivity']
    rms = float(settings['rms'])
    if not math.isfinite(rms) or rms <= 0:
        raise ValueError('Invalid calibrated perturbation RMS')
    cases = {c['id']: c for c in spec['cases']}
    selected = [cases[pid] for pid in spec['replay_ids']]
    if len(selected) != 500 or len({c['context'] for c in selected}) != 50:
        raise ValueError('Expected the complete 500-pair / 50-history sweep')
    if set(c['task'] for c in selected) != set(TASKS):
        raise ValueError('Expected the ten declared seen tasks')
    if any(len({c['context'] for c in selected if c['task']==t})!=5 for t in TASKS):
        raise ValueError('Expected five validation histories per task')
    return source, m, selected, rms


def freeze(directory, manifest):
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError('Choose a fresh campaign directory')
    directory.mkdir(parents=True)
    manifest['source_digest'] = snapshot(directory/'source.zip')
    save_json(directory/'manifest.json', manifest)
    for job in manifest['jobs']:
        save_json(directory/'jobs'/job['name']/'settings.json', job)
    return manifest


def validate_hours(hours):
    if not math.isfinite(hours) or hours <= 0 or hours * 60 != round(hours * 60):
        raise ValueError('Choose a positive whole-minute walltime')


def plan_actions(directory, source, seeds_per_history=3, hours=3):
    from wan_va.noise_inversion.diagnostics import verify_inputs
    validate_hours(hours)
    if seeds_per_history < 1:
        raise ValueError('Seeds per history must be positive')
    source, original, cases, rms = source_protocol(source)
    grouped = defaultdict(list)
    for case in cases:
        grouped[case['task'], case['context']].append(case)
    chosen = []
    for group in grouped.values():
        if len(group) < seeds_per_history:
            raise ValueError('Not enough saved seeds for every history')
        chosen.extend(sorted(group, key=lambda c:(int(c['record']['seed']),c['id']))[:seeds_per_history])
    inputs = {str(source/'manifest.json'):file_sha256(source/'manifest.json')}
    for case in chosen:
        context = read_json(case['context'])
        if context['split'] != 'val':
            raise ValueError('Non-validation context selected')
        paths = [case['context'], case['record']['pair'], context['initial'], context['demo_latent'], *context['history']]
        # Freeze only the inputs used by ICL; neither adapter predictions nor inversion targets are used.
        case['inputs'] = {str(Path(p).resolve()):file_sha256(p) for p in paths}
        inputs.update(case['inputs'])
    verify_inputs(inputs)
    jobs = [dict(name='actions_'+task,kind='action_sensitivity',task=task,
                 cases=[c['id'] for c in chosen if c['task']==task],submissions=[],depends_on=None)
            for task in TASKS]
    spec = dict(cases=chosen, perturbation=dict(rms=rms,seed=original['diagnostics']['sensitivity']['seed']),
                repeat_ids=[j['cases'][0] for j in jobs])
    return freeze(directory,dict(schema_version=1,stage='action_sensitivity',split='val',
        source=str(source),inputs=inputs,settings=dict(cluster=original['settings']['cluster'],hours=hours),
        action_sensitivity=spec,jobs=jobs,inversion_used=False,
        protocol='Same five validation histories per task; first three numeric saved seeds per history. ICL, +delta, -delta at frozen RMS. Same video/action noise; repeat first baseline case of each task. No inversion or adapter inference.'))


def plan_live(directory, source, hours=3, episode_timeout=2400):
    from wan_va.noise_inversion.dataset import load_examples
    from .unseen import check_demo
    validate_hours(hours)
    if not 0 < episode_timeout < hours * 3600:
        raise ValueError('Episode timeout must be shorter than job walltime')
    source, original, cases, rms = source_protocol(source)
    dataset = Path(original['diagnostics']['dataset']).resolve()
    scenes, seeds = [600000,600001,600002], [920001,920002,920003]
    records = load_examples(dataset)
    if set(c['task'] for _,c in records) != set(TASKS):
        raise ValueError('Expected ten-task seen training collection')
    if set(seeds) & {int(r['seed']) for r,_ in records}:
        raise ValueError('Sampling seed overlaps collected seeds')
    known = {int(c['simulator_seed']) for _,c in records if c.get('simulator_seed') is not None}
    if known & set(scenes):
        raise ValueError('Requested scenes overlap known dataset seeds')
    pools=defaultdict(set)
    for _,c in records:
        if c['split']=='val': pools[c['task']].add(str(Path(c['demo_latent']).resolve()))
    inputs={str(source/'manifest.json'):file_sha256(source/'manifest.json'),
            str(dataset/'manifest.json'):file_sha256(dataset/'manifest.json')}
    jobs=[]
    for task in TASKS:
        pool=sorted(pools[task])
        if not pool: raise ValueError('Missing validation demo for '+task)
        for index,(scene,seed) in enumerate(zip(scenes,seeds)):
            demo=pool[index % len(pool)]
            check_demo(Path(demo));inputs[demo]=file_sha256(demo)
            jobs.append(dict(name=f'{task}_{scene}_noise_{seed}',kind='evaluate',task=task,
                scene=scene,sampling_seed=seed,demo_latent=demo,methods=list(METHODS),
                reserved_scenes=sorted(known|set(scenes)),submissions=[],depends_on=None))
    return freeze(directory,dict(schema_version=1,stage='policy_sensitivity_rollouts',split='val',
        source=str(source),dataset=str(dataset),inputs=inputs,jobs=jobs,fixed_scenes=True,
        perturbation_rms=rms,perturbation_seed=original['diagnostics']['sensitivity']['seed'],
        episode_timeout_seconds=episode_timeout,inversion_used=False,
        settings=dict(stage=5,cluster=original['settings']['cluster'],hours=hours,
                      scene_count=3,scene_start=600000,sampling_seed=920001),
        protocol='Ten seen tasks, three fresh scene/noise combinations each: 600000/920001, 600001/920002, 600002/920003. All methods retain ICL/cached captions. Same validation demo and instruction within combination. Random +/- video noise every chunk; fixed action-noise stream. Scene separation from HumanGen is unknown.'))


def validate_live_chunks(records, expected):
    from wan_va.noise_inversion.dataset import stable_id
    if not records:
        raise ValueError('No completed policy chunks')
    for index,row in enumerate(records):
        actual=row.get('policy_perturbation',{})
        if row.get('chunk')!=index or any(actual.get(k)!=v for k,v in expected.items()):
            raise ValueError('Incorrect chunk or perturbation settings')
        if actual.get('chunk_seed') != int(stable_id(expected['seed'], expected['key'], index)[:15], 16):
            raise ValueError('Incorrect perturbation direction seed')
        if row.get('inversion_used') is not False or row.get('reconstruction_error') is not None or row.get('method')!='icl':
            raise ValueError('Policy sensitivity must use ICL without inversion')
        if not row.get('original_video_noise_sha256') or not row.get('action_noise_sha256'):
            raise ValueError('Missing paired noise digests')
        want = expected['rms']**2 if expected['sign'] else 0
        if not math.isclose(actual.get('input_mse',float('nan')),want,rel_tol=1e-4,abs_tol=1e-7):
            raise ValueError('Perturbation magnitude mismatch')


def run_action_job(campaign, manifest, job):
    import os
    from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy
    from evaluation.robotwin.watchdog import guarded_call
    from wan_va.noise_inversion.diagnostics import verify_inputs
    verify_inputs(manifest['inputs'])
    spec=manifest['action_sensitivity'];cases={c['id']:c for c in spec['cases']}
    client=WebsocketClientPolicy(host='127.0.0.1',port=int(os.environ['PORT']))
    os.environ['NOISE_INVERSION_STEP_TIMEOUT']='900'
    for i,pid in enumerate(job['cases'],1):
        path=campaign/'actions'/pid/'record.json'
        if read_json(path,{}).get('status')!='completed':
            result=guarded_call('action sensitivity '+pid,client.infer,
                dict(action_sensitivity_case=cases[pid],policy_sensitivity=spec['perturbation'],
                     output=str(path.parent),repeat_baseline=pid in spec['repeat_ids']))['action_sensitivity']
            if result.get('status')!='completed': raise ValueError('Incomplete action sensitivity')
        print(f"{job['task']}: {i}/{len(job['cases'])} action cases",flush=True)
    return dict(status='completed',task=job['task'],pairs=len(job['cases']))


def action_report(directory, plots=False):
    m=read_json(directory/'manifest.json');spec=m['action_sensitivity'];rows=[];complete=0
    for case in spec['cases']:
        r=read_json(directory/'actions'/case['id']/'record.json',{})
        if r.get('status')!='completed': continue
        if (r.get('id'),r.get('task'),r.get('context'),r.get('seed')) != (
            case['id'],case['task'],case['context'],case['record']['seed']):
            raise ValueError('Action record identity mismatch')
        if r.get('inversion_used') is not False or r.get('perturbation_rms')!=spec['perturbation']['rms']:
            raise ValueError('Unexpected inversion or perturbation magnitude in action record')
        complete+=1
        for branch in ('plus','minus'):
            rows.append(dict(id=case['id'],task=case['task'],context=case['context'],chunk=case['chunk'],
                             seed=case['record']['seed'],branch=branch,**r['metrics'][branch]))
    metrics=['normalized_action_mse','normalized_action_mae','normalized_action_max_abs','video_mse','gripper_midpoint_disagreement']
    def aggregate(group):
        return {k:stats.mean(r[k] for r in group if r.get(k) is not None)
                if any(r.get(k) is not None for r in group) else None for k in metrics}
    groups=defaultdict(list)
    for row in rows: groups[row['task'],row['context']].append(row)
    histories=[dict(task=t,context=c,pairs=len({r['id'] for r in group}),**aggregate(group))
               for (t,c),group in sorted(groups.items())]
    task_rows=[dict(task=t,histories=len(group),**aggregate(group))
               for t in TASKS if (group:=[r for r in histories if r['task']==t])]
    summary=dict(planned_pairs=len(spec['cases']),completed_pairs=complete,
        histories=len(histories),perturbation=spec['perturbation'],tasks=task_rows,
        macro=aggregate(task_rows) if task_rows else {},inversion_used=False,
        note='Mean signs/seeds within history, then histories within tasks, then equal tasks. Max-abs column is mean of branch maximum absolute errors. Gripper metric is disagreement about normalized midpoint, not measured task success. Partial reports can have imbalanced coverage.',
        jobs=[dict(job=j['name'],**job_state(directory,j)) for j in m.get('jobs',[])])
    write_csv(directory/'action_pairs.csv',rows);write_csv(directory/'action_histories.csv',histories)
    write_csv(directory/'action_tasks.csv',task_rows);save_json(directory/'analysis.json',summary)
    if plots and task_rows: plot_actions(directory,task_rows,complete,len(spec['cases']))
    return summary


def live_summary(groups):
    """All three methods must complete; retain baseline failures and pairing."""
    result=[]
    for method in METHODS:
        baseline=sum(g['icl'] for g in groups);successes=sum(g[method] for g in groups)
        retained=sum(g['icl'] and g[method] for g in groups)
        regressions=baseline-retained
        rescues=sum(not g['icl'] and g[method] for g in groups)
        gain=100*(successes-baseline)/len(groups) if groups else None
        # One noise seed per actual scene; resample paired task/scene clusters equally by task.
        clusters=defaultdict(list)
        for g in groups: clusters[g['task'],g['accepted_scene']].append(g)
        by_task=defaultdict(list)
        for (task,_),cluster in clusters.items(): by_task[task].append(cluster)
        boot=[];rng=random.Random(1234)
        if len(clusters)>1:
            for _ in range(1000):
                sample=[g for values in by_task.values() for cluster in rng.choices(values,k=len(values)) for g in cluster]
                boot.append(100*stats.mean(int(g[method])-int(g['icl']) for g in sample))
            boot.sort()
        result.append(dict(method=method,valid=len(groups),successes=successes,
            success_percent=100*successes/len(groups) if groups else None,
            baseline_successes=baseline,retained_successes=retained,regressions=regressions,
            rescues=rescues,retention_percent=100*retained/baseline if baseline else None,
            gain_percent=gain,paired_scene_ci_low=boot[25] if boot else None,
            paired_scene_ci_high=boot[974] if boot else None))
    return result


def live_report(directory, plots=False):
    m=read_json(directory/'manifest.json');groups=[];trials=[];jobs=[]
    for j in m['jobs']:
        summary=read_json(directory/'jobs'/j['name']/'summary.json',{})
        methods=summary.get('methods',{})
        complete=all(methods.get(k,{}).get('status')=='completed' for k in METHODS)
        jobs.append(dict(job=j['name'],**job_state(directory,j),matched_complete=complete))
        for method in METHODS:
            trials.append(dict(task=j['task'],scene=j['scene'],sampling_seed=j['sampling_seed'],method=method,
                accepted_scene=summary.get('scene'),instruction=summary.get('task_instruction'),demo=j['demo_latent'],
                matched_complete=complete,**methods.get(method,dict(status='pending'))))
        if not complete: continue
        folder=directory/'trials'/j['task']/f"scene_{j['scene']}_noise_{j['sampling_seed']}"
        chunks=[];identities=[]
        for method in METHODS:
            ep=read_episode(folder/method)
            identities.append((ep['simulator_seed'],ep['task_instruction']))
            if ep.get('selected_reference',{}).get('latent') not in (None,j['demo_latent']):
                raise ValueError('Completed method demo mismatch')
            expected=dict(rms=m['perturbation_rms'],seed=m['perturbation_seed'],
                sign={'icl':0,'icl_plus':1,'icl_minus':-1}[method],
                key=f"{j['task']}:{j['scene']}:{j['sampling_seed']}")
            if ep['server'].get('policy_perturbation')!=expected or ep['server'].get('noise_method')!='icl':
                raise ValueError('Completed policy metadata mismatch')
            records=[json.loads(line) for line in (folder/method/'noise/chunks.jsonl').read_text().splitlines()]
            validate_live_chunks(records,expected);chunks.append(records)
        if len(set(identities))!=1: raise ValueError('Unmatched scene/instruction')
        for index in range(min(map(len,chunks))):
            for field in ('original_video_noise_sha256','action_noise_sha256'):
                if len({c[index][field] for c in chunks})!=1:
                    raise ValueError('Paired noise differs across methods')
        groups.append(dict(task=j['task'],scene=j['scene'],accepted_scene=identities[0][0],
                           **{k:methods[k]['success'] for k in METHODS}))
    task_rows=[]
    for task in TASKS:
        subset=[g for g in groups if g['task']==task]
        task_rows += [dict(task=task,**row) for row in live_summary(subset)]
    overall=live_summary(groups)
    result=dict(planned_combinations=len(m['jobs']),completed_combinations=len(groups),
        planned_episodes=3*len(m['jobs']),overall=overall,tasks=task_rows,jobs=jobs,
        perturbation_rms=m['perturbation_rms'],inversion_used=False,
        note='Three-way matched comparisons against ICL. Retention denominator is baseline successes; zero gives null. Noise and scene vary together. CIs are descriptive task-stratified paired scene bootstrap intervals. Plus/minus share scenes; never pool as independent trials. Partial reports may be imbalanced.')
    write_csv(directory/'trials.csv',trials);write_csv(directory/'success.csv',task_rows)
    write_csv(directory/'overall.csv',overall);save_json(directory/'analysis.json',result)
    if plots:
        plot_live(directory,overall,len(groups),len(m['jobs']))
        plot_live_tasks(directory,task_rows)
    return result


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def job_state(directory,job):
    root=directory/'jobs'/job['name']
    saved=read_json(root/'summary.json',{})
    timing=read_json(root/'diagnostics/job_timing.json',{})
    return dict(status=saved.get('status','incomplete' if timing.get('exit_code',0) else 'pending'),
                gpu_hours=(timing.get('allocated_seconds') or 0)/3600)


def plot_actions(directory,rows,completed,planned):
    plt=plotting();fig,axes=plt.subplots(1,2,figsize=(12,5))
    labels=[r['task'].replace('_',' ') for r in rows]
    for ax,key,title in zip(axes,['normalized_action_mse','gripper_midpoint_disagreement'],
                            ['Normalized action MSE versus unperturbed ICL','Gripper midpoint disagreement']):
        ax.barh(labels,[r[key] or 0 for r in rows]);ax.set_title(title);ax.invert_yaxis()
        ax.set_xlabel('Signs/seeds → histories → task mean')
    fig.suptitle(f'Validation action sensitivity: {completed}/{planned} cases');fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(directory/f'action_sensitivity.{ext}',dpi=180)
    plt.close(fig)


def plot_live(directory,rows,completed,planned):
    plt=plotting();fig,axes=plt.subplots(1,3,figsize=(12,4))
    labels=['ICL','ICL +δ','ICL −δ']
    for ax,key,title in zip(axes,['success_percent','retention_percent','gain_percent'],
                            ['Task success (%)','Baseline-success retention (%)','Paired gain versus ICL (pp)']):
        values=[r[key] if r[key] is not None else float('nan') for r in rows]
        ax.bar(range(len(labels)),values)
        ax.set_xticks(range(len(labels)),labels)
        ax.set_xlim(-.6,len(labels)-.4)
        ax.set_title(title);ax.axhline(0,color='gray',lw=.8)
        if key!='gain_percent':ax.set_ylim(0,105)
        for i,r in enumerate(rows):
            label=(f"{r['successes']}/{r['valid']}" if key=='success_percent' else
                   f"{r['retained_successes']}/{r['baseline_successes']}" if key=='retention_percent' else
                   f"R+{r['rescues']} / R−{r['regressions']}")
            ax.text(i,.02,label,transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
    fig.suptitle(f'Matched live ICL sensitivity: {completed}/{planned} scene/noise combinations');fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(directory/f'policy_success.{ext}',dpi=180)
    plt.close(fig)


def plot_live_tasks(directory,rows):
    plt=plotting();fig,ax=plt.subplots(figsize=(11,6))
    for offset,method in enumerate(METHODS):
        group=[r for r in rows if r['method']==method]
        ax.barh([i+(offset-1)*.25 for i in range(len(TASKS))],
                [r['success_percent'] if r['success_percent'] is not None else float('nan') for r in group],
                height=.25,label=method)
    ax.set_yticks(range(len(TASKS)),[t.replace('_',' ') for t in TASKS]);ax.invert_yaxis()
    ax.set(xlim=(0,105),xlabel='Success (%) on three-way matched combinations',title='Live ICL noise sensitivity by task')
    ax.legend();fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(directory/f'policy_tasks.{ext}',dpi=180)
    plt.close(fig)


def report(directory,plots=False):
    directory=Path(directory).resolve();stage=read_json(directory/'manifest.json')['stage']
    if stage=='action_sensitivity':return action_report(directory,plots)
    if stage=='policy_sensitivity_rollouts':return live_report(directory,plots)
    raise ValueError('Unsupported sensitivity stage')


def main():
    p=argparse.ArgumentParser(description=__doc__);commands=p.add_subparsers(dest='command',required=True)
    for command in ('plan-actions','plan-live'):
        sub=commands.add_parser(command);sub.add_argument('--source',type=Path,required=True)
        sub.add_argument('--directory',type=Path,required=True);sub.add_argument('--hours',type=float,default=3)
        if command=='plan-actions':sub.add_argument('--seeds-per-history',type=int,default=3)
        else:sub.add_argument('--episode-timeout',type=int,default=2400)
    sub=commands.add_parser('report');sub.add_argument('--directory',type=Path,required=True);sub.add_argument('--plots',action='store_true')
    sub=commands.add_parser('check-smoke');sub.add_argument('--directory',type=Path,required=True)
    a=p.parse_args()
    if a.command=='plan-actions':
        m=plan_actions(a.directory,a.source,a.seeds_per_history,a.hours)
        print(f"Planned {len(m['action_sensitivity']['cases'])} action cases + {len(m['action_sensitivity']['repeat_ids'])} baseline repeats; {len(m['jobs'])} jobs. No submission.")
    elif a.command=='plan-live':
        m=plan_live(a.directory,a.source,a.hours,a.episode_timeout)
        print(f"Planned {len(m['jobs'])} matched combinations / {3*len(m['jobs'])} episodes. No submission.")
    elif a.command=='report':print(json.dumps(report(a.directory,a.plots),indent=2))
    else:
        m=read_json(a.directory/'manifest.json');job=m['jobs'][0]['name']
        s=read_json(a.directory/'jobs'/job/'summary.json',{})
        print(json.dumps(dict(job=job,summary=s),indent=2))
        if s.get('status')!='completed':raise SystemExit('Smoke not completed; inspect logs before scaling')
        checked=report(a.directory)
        expected=len(m['jobs'][0]['cases']) if m['stage']=='action_sensitivity' else 1
        completed=checked.get('completed_pairs',checked.get('completed_combinations',0))
        if completed < expected:
            raise SystemExit('Smoke summary exists but matched records are missing')
        print('Smoke records and matching checks passed.')


if __name__=='__main__':main()
