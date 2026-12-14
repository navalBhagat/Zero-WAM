"""CPU protocol tests: paired streams, masks, no inversion, frozen plans and reporting."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from wan_va.noise_inversion.policy_sensitivity import (
    perturb_video, action_metrics, replay_action_sensitivity,
)
from experiments.noiseicl.policy_sensitivity import (
    plan_actions, plan_live, live_summary, validate_live_chunks, report, TASKS, METHODS,
)
from wan_va.noise_inversion.dataset import stable_id
from wan_va.noise_inversion.records import save_json


def settings(sign=1):
    return dict(rms=.25,seed=7654321,key='task:600000:920001',sign=sign)


def test_perturbation_is_opposite_masked_and_does_not_consume_rng():
    original=torch.ones(1,48,2,4,4)
    before=torch.random.get_rng_state()
    plus,rec=perturb_video(original,settings(1),0)
    minus,_=perturb_video(original,settings(-1),0)
    base,_=perturb_video(original,settings(0),0)
    assert torch.equal(before,torch.random.get_rng_state())
    assert torch.equal(plus[:,:,:1],original[:,:,:1])
    assert torch.allclose(plus+minus,2*original)
    assert torch.equal(base,original)
    assert rec['input_mse']==pytest.approx(.25**2)
    later,_=perturb_video(original,settings(1),1)
    assert not torch.equal(later[:,:,:1],original[:,:,:1])


def test_action_error_excludes_inactive_and_unexecuted_first_frame():
    baseline=torch.zeros(1,30,2,16,1);prediction=baseline.clone()
    prediction[:,14:28]=999;prediction[:,:,:1]=888
    assert action_metrics(prediction,baseline,[True]*14+[False]*14+[True]*2,0)['normalized_action_mse']==0
    prediction[:,0,1:]=1
    assert action_metrics(prediction,baseline,[True]*14+[False]*14+[True]*2,0)['normalized_action_mse']==pytest.approx(1/16)


class FakeServer:
    def __init__(self):
        self.device='cpu';self.dtype=torch.float32
        self.job_config=SimpleNamespace(video_state_fp32=True,num_inference_steps=50,model_path='/fake/model')
        self.action_mask=torch.tensor([True]*14+[False]*14+[True]*2)
        self.streaming_vae=SimpleNamespace(feat_cache=[])
        self.calls=[]
    def _infer_icl(self,obs):
        self.calls.append(obs)
        self.last_predicted_latents=obs['video_noise'].clone()
        self.last_predicted_latents[:,:,:1]=obs['initial_latent']
        self.last_predicted_actions=obs['action_noise'].clone()+obs['video_noise'].mean()
        return self.last_predicted_actions


def test_recorded_actions_use_identical_action_noise_and_never_reverse(tmp_path):
    initial=tmp_path/'initial.pt';torch.save({'initial_frame':torch.zeros(1,48,1,4,4)},initial)
    context=tmp_path/'context.json';save_json(context,dict(split='val',chunk=0))
    original=torch.randn(1,48,2,4,4);mask=torch.ones_like(original);mask[:,:,:1]=0
    action=torch.randn(1,30,2,16,1);pair=tmp_path/'pair.pt'
    torch.save(dict(original=original,mask=mask,action_noise=action),pair)
    case=dict(id='pair',task='task',context=str(context),inputs={},
        record=dict(pair=str(pair),seed=22,solver_steps=50,dtype='torch.float32',model_path='/fake/model'))
    server=FakeServer()
    def build(use_demo):
        assert use_demo;server.use_icl=server.use_text=True
    session=SimpleNamespace(initial_frame=torch.zeros(1,48,1,4,4),build_context=build)
    request=dict(action_sensitivity_case=case,policy_sensitivity=dict(rms=.25,seed=7654321),
                 output=str(tmp_path/'output'),repeat_baseline=True)
    with patch('wan_va.noise_inversion.collection.recorded_session',return_value=session), \
         patch('wan_va.noise_inversion.online.OnlineSession.reverse',side_effect=AssertionError('No inversion')):
        result=replay_action_sensitivity(server,request)['action_sensitivity']
        assert result['status']=='completed' and result['inversion_used'] is False
        assert len(server.calls)==4
        assert all(torch.equal(c['action_noise'],action) for c in server.calls)
        assert result['metrics']['repeat']['normalized_action_mse']==0
        replay_action_sensitivity(server,request)
        assert len(server.calls)==4  # Completed cases are resumed without recomputation.


def fixture_source(tmp_path):
    source=tmp_path/'source';dataset=tmp_path/'dataset';save_json(dataset/'manifest.json',{})
    cases=[]
    for task in TASKS:
        for h in range(5):
            c=tmp_path/f'{task}_{h}.json';initial=tmp_path/f'{task}_{h}.pt'
            initial.write_bytes(b'fake');demo=tmp_path/f'{task}_demo_{h}.pth';demo.write_bytes(b'fake')
            save_json(c,dict(task=task,split='val',chunk=h,initial=str(initial),demo_latent=str(demo),history=[]))
            for seed in range(10):
                pid=f'{task}_{h}_{seed}';pair=tmp_path/(pid+'.pt');pair.write_bytes(b'fake')
                cases.append(dict(id=pid,task=task,context=str(c),chunk=h,record=dict(seed=seed,pair=str(pair))))
                save_json(source/'replay'/pid/'record.json',dict(status='completed'))
    save_json(source/'manifest.json',dict(stage='icl_sensitivity',settings=dict(cluster='das6'),
        diagnostics=dict(split='val',dataset=str(dataset),cases=cases,replay_ids=[c['id'] for c in cases],
                         sensitivity=dict(rms=.25,seed=7654321))))
    return source,cases


def test_action_plan_covers_all_histories_and_three_fixed_seeds(tmp_path):
    source,cases=fixture_source(tmp_path)
    with patch('experiments.noiseicl.policy_sensitivity.snapshot',return_value='frozen'):
        m=plan_actions(tmp_path/'actions',source)
    assert len(m['action_sensitivity']['cases'])==150
    assert len(m['action_sensitivity']['repeat_ids'])==10
    assert {c['record']['seed'] for c in m['action_sensitivity']['cases']}=={0,1,2}
    assert len(m['jobs'])==10 and m['inversion_used'] is False


def test_live_plan_pairs_three_scenes_with_three_sampling_seeds(tmp_path):
    source,cases=fixture_source(tmp_path)
    records=[(dict(seed=3),dict(task=t,split='val',demo_latent=str(tmp_path/f'{t}_demo_0.pth'),simulator_seed=None)) for t in TASKS]
    with patch('experiments.noiseicl.policy_sensitivity.snapshot',return_value='frozen'), \
         patch('wan_va.noise_inversion.dataset.load_examples',return_value=records), \
         patch('experiments.noiseicl.unseen.check_demo'):
        m=plan_live(tmp_path/'live',source)
    assert len(m['jobs'])==30
    assert {(j['scene'],j['sampling_seed']) for j in m['jobs']}=={(600000,920001),(600001,920002),(600002,920003)}
    assert all(j['methods']==METHODS for j in m['jobs'])
    assert m['fixed_scenes'] and m['inversion_used'] is False


def test_live_plan_rejects_collected_sampling_seed_overlap(tmp_path):
    source,cases=fixture_source(tmp_path)
    records=[(dict(seed=920001),dict(task=t,split='val',demo_latent='fake')) for t in TASKS]
    with patch('wan_va.noise_inversion.dataset.load_examples',return_value=records):
        with pytest.raises(ValueError,match='overlaps collected'):plan_live(tmp_path/'bad',source)
    assert not (tmp_path/'bad').exists()


def test_live_retention_keeps_failures_and_does_not_pool_signs():
    groups=[dict(task='task',accepted_scene=i,icl=b,icl_plus=p,icl_minus=m)
            for i,(b,p,m) in enumerate([(True,True,False),(True,False,True),(False,True,False)])]
    rows=live_summary(groups);plus=rows[1];minus=rows[2]
    assert plus['baseline_successes']==2 and plus['retained_successes']==1
    assert plus['regressions']==1 and plus['rescues']==1
    assert plus['retention_percent']==50 and plus['valid']==3
    assert minus['rescues']==0
    assert live_summary([dict(task='t',accepted_scene=1,icl=False,icl_plus=True,icl_minus=False)])[1]['retention_percent'] is None


def test_live_chunks_reject_inversion_and_wrong_magnitude():
    expected=settings();chunk_seed=int(stable_id(expected['seed'],expected['key'],0)[:15],16)
    row=dict(chunk=0,policy_perturbation=dict(**expected,chunk_seed=chunk_seed,input_mse=.25**2),
        inversion_used=False,reconstruction_error=None,method='icl',original_video_noise_sha256='v',action_noise_sha256='a')
    validate_live_chunks([row],expected)
    row['inversion_used']=True
    with pytest.raises(ValueError,match='without inversion'):validate_live_chunks([row],expected)
    row['inversion_used']=False;row['policy_perturbation']['input_mse']=.01
    with pytest.raises(ValueError,match='magnitude'):validate_live_chunks([row],expected)


def test_action_report_averages_seeds_before_histories_and_renders(tmp_path):
    cases=[]
    for h,values in enumerate(([1.,3.],[10.])):
        for seed,value in enumerate(values):
            pid=f'{h}_{seed}';case=dict(id=pid,task=TASKS[0],context=str(h),chunk=h,record=dict(seed=seed));cases.append(case)
            metrics=dict(normalized_action_mse=value,normalized_action_mae=value,normalized_action_max_abs=value,
                video_mse=value,gripper_midpoint_disagreement=0.)
            save_json(tmp_path/'actions'/pid/'record.json',dict(status='completed',id=pid,task=TASKS[0],context=str(h),seed=seed,
                inversion_used=False,perturbation_rms=.25,metrics=dict(plus=metrics,minus=metrics)))
    save_json(tmp_path/'manifest.json',dict(stage='action_sensitivity',action_sensitivity=dict(cases=cases,perturbation=dict(rms=.25))))
    result=report(tmp_path,plots=True)
    assert result['macro']['normalized_action_mse']==6 # mean(history means 2,10), not pair mean.
    assert (tmp_path/'action_sensitivity.png').is_file()


def test_live_execution_and_report_keep_icl_and_preserve_completed_failures(tmp_path,monkeypatch):
    from experiments.noiseicl.execution import evaluate
    campaign=tmp_path/'live';job=dict(name='scene',kind='evaluate',task=TASKS[0],scene=600000,
        sampling_seed=920001,demo_latent='/demo',methods=METHODS,reserved_scenes=[600000])
    manifest=dict(stage='policy_sensitivity_rollouts',settings=dict(sampling_seed=920001,scene_start=600000,scene_count=3),
        perturbation_rms=.25,perturbation_seed=7654321,fixed_scenes=True,jobs=[job],inputs={})
    calls=[]
    def run(command,**kwargs):
        env=kwargs['env'];calls.append(env)
        folder=Path(command[-2]);expected=json.loads(env['NOISE_POLICY_PERTURBATION'])
        assert env['NOISE_METHOD']=='icl' and env['USE_TEXT']=='1'
        sign=expected['sign'];seed=int(stable_id(expected['seed'],expected['key'],0)[:15],16)
        save_json(folder/'config.json',dict(episodes=[dict(status='completed',success=sign==1,
            simulator_seed=600000,task_instruction='fixed',rollout_chunks=1,
            selected_reference=dict(latent='/demo'),server=dict(noise_method='icl',use_text=True,use_icl=True,
                cached_caption_used=True,model_text='',target_text_source='empty',policy_perturbation=expected))]))
        folder.joinpath('noise').mkdir(parents=True,exist_ok=True)
        row=dict(chunk=0,method='icl',inversion_used=False,reconstruction_error=None,
            original_video_noise_sha256='v',action_noise_sha256='a',fallback=False,seconds=1,
            policy_perturbation=dict(**expected,chunk_seed=seed,input_mse=.25**2 if sign else 0))
        (folder/'noise/chunks.jsonl').write_text(json.dumps(row)+'\n')
    monkeypatch.setattr('experiments.noiseicl.execution.subprocess.run',run)
    summary=evaluate(campaign,manifest,job)
    assert summary['status']=='completed' and len(calls)==3
    assert calls[1]['NOISE_REFERENCE_EPISODE'].endswith('/icl')
    assert summary['methods']['icl']['success'] is False
    assert evaluate(campaign,manifest,job)['status']=='completed' and len(calls)==3
    save_json(campaign/'manifest.json',manifest);save_json(campaign/'jobs/scene/summary.json',summary)
    result=report(campaign,plots=True)
    assert result['completed_combinations']==1
    assert result['overall'][1]['rescues']==1
    assert (campaign/'policy_success.png').is_file() and (campaign/'policy_tasks.svg').is_file()
    log=campaign/'trials'/TASKS[0]/'scene_600000_noise_920001/icl_plus/noise/chunks.jsonl'
    row=json.loads(log.read_text());row['action_noise_sha256']='different';log.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError,match='Paired noise differs'):report(campaign)


def test_live_online_perturbs_video_only_and_keeps_episode_streams(tmp_path,monkeypatch):
    import importlib.util
    import sys
    from wan_va.noise_inversion.online import OnlineSession
    file=Path(__file__).resolve().parents[2]/'tests/test_noiseicl_online.py'
    spec=importlib.util.spec_from_file_location('online_fixture',file)
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    monkeypatch.setitem(sys.modules,'wan_va.modules.icl_model',SimpleNamespace(OBSERVATION_CACHE_TYPE=0))
    sessions=[];outputs=[]
    with patch.object(OnlineSession,'reverse',side_effect=AssertionError('No inversion')):
        for name,sign in [('icl',0),('plus',1),('minus',-1)]:
            server=fixture.Server()
            session=OnlineSession(server,dict(prompt='',icl_video_path='',icl_latent_path='demo',
                noise_session=dict(method='icl',directory=str(tmp_path/name),seed=920001,policy_perturbation=settings(sign))))
            session.initial_frame=torch.zeros(1,48,1,4,4);session.encoder_cache=[]
            outputs.append(session.sample({}));sessions.append(session)
    assert torch.allclose(outputs[1]+outputs[2],2*outputs[0],atol=1e-6)
    rows=[json.loads((s.root/'chunks.jsonl').read_text()) for s in sessions]
    assert len({r['original_video_noise_sha256'] for r in rows})==1
    assert len({r['action_noise_sha256'] for r in rows})==1
    next_draws=[s.noise() for s in sessions]
    assert all(torch.equal(next_draws[0][0],v) and torch.equal(next_draws[0][1],a) for v,a in next_draws)
