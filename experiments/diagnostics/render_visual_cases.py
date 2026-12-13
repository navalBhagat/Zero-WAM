#!/usr/bin/env python3
"""Decode six frozen representative cases with the VAE only; no new sampling."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_record(case, record):
    if record.get('status')!='completed':
        raise ValueError('Selected replay is not completed')
    for key,value in [('id',case['representative_pair']),('task',case['task']),
                      ('context',case['context']),('chunk',case['chunk']),('seed',case['seed'])]:
        if str(record.get(key))!=str(value):
            raise ValueError(f'Selected replay identity mismatch: {key}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection',type=Path,default=ROOT/'experiments/stages/20_visual_review/200m/selection.json')
    p.add_argument('--campaign',type=Path,default=ROOT/'experiments/stages/12_test_replay/200m')
    p.add_argument('--vae',type=Path,default=ROOT/'checkpoints/zero-wam-posttrain-robotwin/vae')
    p.add_argument('--output',type=Path,default=ROOT/'experiments/stages/20_visual_review/200m/decoded')
    a=p.parse_args()
    selection=json.loads(a.selection.read_text())
    if selection.get('split')!='test' or selection.get('correction_strength')!=1:
        raise ValueError('Expected fixed full-strength test selection')
    cases=selection['cases']
    if len(cases)!=6 or len({c['representative_pair'] for c in cases})!=6:
        raise ValueError('Expected six distinct selected cases')
    prepared=[]
    for case in cases:
        folder=a.campaign/'replay'/case['representative_pair']
        record=json.loads((folder/'record.json').read_text())
        validate_record(case,record)
        if not (folder/'videos.pt').is_file():
            raise FileNotFoundError(folder/'videos.pt')
        prepared.append((case,folder,record))
    import torch
    from diffusers import AutoencoderKLWan
    from wan_va.noise_inversion.replay_preview import write_preview
    if not torch.cuda.is_available():
        raise RuntimeError('Run inside a GPU allocation, not on the login node')
    if not a.vae.is_dir():
        raise FileNotFoundError(a.vae)
    a.output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(a.selection,a.output/'selection.json')
    vae=AutoencoderKLWan.from_pretrained(str(a.vae),torch_dtype=torch.float32,local_files_only=True).to('cuda')
    vae.eval().requires_grad_(False)
    server=SimpleNamespace(vae=vae,device=torch.device('cuda'),phase_separation=False)
    provenance=dict(selection_sha256=sha(a.selection),campaign=str(a.campaign.resolve()),
        vae=str(a.vae.resolve()),vae_config_sha256=sha(a.vae/'config.json'),
        decoder_sha256=sha(ROOT/'wan_va/noise_inversion/replay_preview.py'),
        renderer_sha256=sha(Path(__file__)),new_sampling=False,cases=[])
    for case,folder,record in prepared:
        label=case['category']; output=a.output/label
        output.mkdir()
        videos=torch.load(folder/'videos.pt',map_location='cpu',weights_only=True)
        required={'teacher','gaussian','oracle','learned','same_demo','wrong_demo'}
        if not required.issubset(videos):
            raise ValueError(f'Missing saved video branches: {required-set(videos)}')
        for name,value in videos.items():
            if not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite video: {label}/{name}')
        print('Decoding',label,case['task'],'chunk',case['chunk'],flush=True)
        write_preview(server,videos,output/'comparison.mp4')
        (output/'record.json').write_text(json.dumps(record,indent=2)+'\n')
        provenance['cases'].append(dict(category=label,pair=case['representative_pair'],
            videos_sha256=sha(folder/'videos.pt'),record_sha256=sha(folder/'record.json'),
            comparison_mp4_sha256=sha(output/'comparison.mp4')))
        (a.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
        del videos
        torch.cuda.empty_cache()
    print('Completed six VAE-only previews:',a.output,flush=True)


if __name__=='__main__': main()
