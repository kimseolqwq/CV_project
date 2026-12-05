"""Score the official classical x4 HAT-L and a fixed DRCT-L/HAT-L mean on registered DIV2K crops."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import yaml

from evaluate_set14 import metrics


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load_hat(ref):
    arch=ref/'HAT/hat/archs/hat_arch.py'
    ckpt=ref/'HAT-L_SRx4_ImageNet-pretrain.pth'
    if digest(arch)!='81d8cecf491975246c9ebb20480898c656f59de020f38b05daa68741e426117f' or digest(ckpt)!='5992bd38522f2b8faf11ea4bd8ee08de92465bb66892166576999afc36d60043':
        raise ValueError('reference artifact mismatch')
    # The inference path only needs BasicSR for registration and these two initialization helpers.
    code=arch.read_text().replace('from basicsr.utils.registry import ARCH_REGISTRY','').replace('@ARCH_REGISTRY.register()','').replace('from basicsr.archs.arch_util import to_2tuple, trunc_normal_', 'from torch.nn.modules.utils import _pair as to_2tuple\nfrom torch.nn.init import trunc_normal_')
    namespace={'__name__':'hat_reference'}
    exec(compile(code,str(arch),'exec'),namespace)
    config=ref/'HAT/options/test/HAT-L_SRx4_ImageNet-pretrain.yml'
    options=yaml.safe_load(config.read_text())
    kwargs=dict(options['network_g'])
    cls=namespace[kwargs.pop('type')]
    model=cls(**kwargs)
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)[options['path']['param_key_g']],strict=True)
    return model.eval(),{'arch_sha256':digest(arch),'weight_sha256':digest(ckpt),'config_sha256':digest(config)}


def score(gt,pred):
    rgb=np.rint(255*np.clip(pred.transpose(1,2,0),0,1)).astype('uint8')
    return list(map(float,metrics(gt,Image.fromarray(rgb))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    a=parser.parse_args()
    project=a.project
    out=project/'CV_project/results/drct_hat_complement_cpu.json'
    cache=project/'runs/hat-complement'
    cache.mkdir(parents=True,exist_ok=True)
    old=project/'runs/drct-relation-pair'
    paired=json.loads((project/'CV_project/results/drct_relation_pair_cpu.json').read_text())
    for name,key in [('protocol.json','protocol_sha256'),('targets.json','teacher_index_sha256')]:
        if digest(old/name)!=paired['spec'][key]:
            raise ValueError(name)
    proto=json.loads((old/'protocol.json').read_text());index=json.loads((old/'targets.json').read_text())
    stream=project/'runs/drct-full64/stream'
    for name,h in proto['stream_sha256'].items():
        if digest(stream/name)!=h:
            raise ValueError(name)
    low,high=[np.load(stream/(n+'.npy'),mmap_mode='r') for n in ('lr','hr')]
    torch.set_num_threads(3)
    model,metadata=load_hat(project/'references')
    spec={**metadata,'source_sha256':digest(Path(__file__)),'torch':str(torch.__version__),'protocol_sha256':digest(old/'protocol.json'),
          'teacher_index_sha256':digest(old/'targets.json'),'splits':{k:proto[k] for k in ('train','hold')}}
    journal=cache/'predictions.json'
    r=json.loads(journal.read_text()) if journal.exists() else {'protocol':spec,'rows':{}}
    if r['protocol']!=spec:
        raise ValueError('different experiment')
    with torch.inference_mode():
        for k in proto['train']+proto['hold']:
            i=proto['steps'][k];path=cache/(k+'.npy')
            artifact=old/(k+'.npz')
            if digest(artifact)!=index[k]:
                raise ValueError(k)
            if k in r['rows'] and path.exists() and digest(path)==r['rows'][k]['sha256']:
                continue
            x=torch.from_numpy(low[i].astype('float32')/255)
            if 'hat_mac' not in r:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
                    model(x)
                costs={e.key:e.flops//2 for e in prof.key_averages() if e.flops and e.key in {'aten::conv2d','aten::mm','aten::addmm','aten::bmm'}}
                if not all(n in costs for n in ('aten::conv2d','aten::bmm','aten::addmm')):
                    raise ValueError(costs)
                r.update(hat_mac=costs,hat_params=sum(p.numel() for p in model.parameters()))
            start=perf_counter()
            pred=model(x)[0,:,64:-64,64:-64].numpy().copy()
            elapsed=perf_counter()-start
            if not np.isfinite(pred).all() or pred.shape!=(3,128,128):
                raise ValueError(k)
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.save(f,pred)
            tmp.replace(path)
            gt=Image.fromarray(high[i,0,:,64:-64,64:-64].transpose(1,2,0))
            with np.load(artifact) as z:
                base=z['single_rgb']
            r['rows'][k]={'drct':score(gt,base),'hat':score(gt,pred),'mean':score(gt,(base+pred)*.5),'sha256':digest(path),'hat_seconds':elapsed}
            tmp=journal.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(journal)
            print('scored',len(r['rows']),flush=True)
    out.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    main()
