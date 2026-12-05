"""Compare fixed four-view, HR-selected and coverage-matched shuffled training targets."""
import argparse
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import mindspore as ms
from mindspore import nn, ops
import numpy as np

from drct_l import shifted_mask
from evaluate_set14 import metrics
from fit_drct_relation_pair import cases_from_cache, load_base, loss_vector, prefix, reconstruct
from pilot_drct_head import save_record
from probe_drct_normalized_y import image, source_ids, Y
from region_pilot import digest


def choose_regions(one, four, gt):
    def region_error(pred):
        residual=(pred-gt).transpose(1,2,0)@Y.astype(np.float64)
        return np.mean(residual.reshape(4,32,4,32)**2,axis=(1,3))
    return region_error(four)<region_error(one)


def verify_and_assign(a):
    previous=a.project/'runs/drct-relation-pair'
    results=a.project/'CV_project/results'
    pair_path=results/'drct_relation_pair_cpu.json'
    paired=json.loads(pair_path.read_text())
    diagnostic=json.loads((results/'drct_teacher_regions_train_cpu.json').read_text())
    if diagnostic['paired_sha256']!=digest(pair_path):
        raise ValueError('source result mismatch')
    for key,file in [('protocol_sha256','protocol.json'),('prefix_index_sha256','prefix/index.json'),
                     ('teacher_index_sha256','targets.json')]:
        if digest(previous/file)!=paired['spec'][key]:
            raise ValueError(file)
    if digest(previous/'output-endpoint.npz')!=paired['arms']['output']['sha256']:
        raise ValueError('wrong fixed endpoint')
    meta=json.loads((previous/'protocol.json').read_text())
    stream=a.project/'runs/drct-full64/stream'
    for name,sha in meta['stream_sha256'].items():
        if digest(stream/name)!=sha:
            raise ValueError(name)
    lr,hr=[np.load(stream/(k+'.npy'),mmap_mode='r') for k in ('lr','hr')]
    ids=source_ids(json.loads((stream/'stream.json').read_text()),a.project/'data/DIV2K/DIV2K_train_LR_bicubic/X4',lr)
    first={}
    for pos,key in enumerate(ids):
        first.setdefault(key,pos)
    keys=list(first)
    if keys[:28]!=meta['train']+meta['hold'] or len(keys)<44:
        raise ValueError('different source stream')
    fresh=keys[28:44]
    spec={'train':meta['train'],'hold':fresh,'hold_steps':{k:first[k] for k in fresh},
          'excluded_previous_hold':meta['hold'],'seed_shuffle':113011,'updates':16,'lr':2e-5,
          'blocks_lr':8,'criterion':{'delta_psnr_min':0.01,'wins_min':9,'delta_ssim_min':0,
          'beat_mean_psnr':['fixed','shuffled']},'pair_sha256':digest(pair_path),
          'source_code_sha256':digest(Path(__file__)),'fixed_endpoint_sha256':paired['arms']['output']['sha256'],
          'device':'CPU','mindspore':ms.__version__}
    specfile=a.cache/'protocol.json'
    if specfile.exists() and json.loads(specfile.read_text())!=spec:
        raise ValueError('different experiment in cache')
    save_record(specfile,spec)
    return previous,meta,paired,diagnostic,lr,hr,spec


def train(a,previous,meta,paired,diag,hr,model,params,mask,spec):
    pindices=json.loads((previous/'prefix/index.json').read_text())['rows']
    refs=json.loads((previous/'targets.json').read_text())
    steps={k:meta['steps'][k] for k in meta['train']}
    for k in steps:
        if digest(previous/'prefix'/(k+'.npz'))!=pindices[k]:
            raise ValueError(k)
    cases=cases_from_cache(SimpleNamespace(cache=previous),{'steps':steps},previous/'prefix',hr,refs)
    rng=np.random.default_rng(spec['seed_shuffle'])
    targets={};regions={}
    for k,i in steps.items():
        with np.load(previous/(k+'.npz')) as z:
            one,four=z['single_rgb'],z['four_rgb']
        gt=hr[i,0,:,64:-64,64:-64].astype(np.float64)/255
        selected=choose_regions(one,four,gt)
        shuffled=rng.permutation(selected.ravel()).reshape(4,4)
        if selected.sum()!=diag['rows'][k]['four_better_regions'] or selected.sum()!=shuffled.sum():
            raise ValueError('mask mismatch '+k)
        regions[k]={};targets[k]={}
        for arm,m in [('selected',selected),('shuffled',shuffled)]:
            regions[k][arm]=m.astype(int).ravel().tolist()
            use_four=np.repeat(np.repeat(m,32,0),32,1)
            targets[k][arm]=ms.Tensor(np.where(use_four[None],four,one)[None])
    journal=a.cache/'training.json'
    rec=json.loads(journal.read_text()) if journal.exists() else {'regions':regions,'arms':{}}
    if rec['regions']!=regions:
        raise ValueError('mask provenance changed')
    init={k:p.asnumpy().copy() for k,p in params.items()}
    scales=ms.Tensor(np.array(paired['train_scales'],np.float32))
    ycoef=ms.Tensor(Y.reshape(1,3,1,1))
    for arm in ('selected','shuffled'):
        dest=a.cache/(arm+'.npz')
        if arm in rec['arms'] and dest.exists() and digest(dest)==rec['arms'][arm]['sha256']:
            continue
        for k,p in params.items():
            p.set_data(ms.Tensor(init[k]))
        opt=nn.Adam(list(params.values()),learning_rate=spec['lr'])
        def objective(*case):
            raw,_=loss_vector(model,mask,ycoef,case)
            v=raw/scales
            return v[0]+v[1]
        grad=ms.value_and_grad(objective,None,opt.parameters)
        log=[]
        for k in spec['train']:
            sample=cases[k]
            loss,grads=grad(*sample[:3],targets[k][arm],*sample[4:])
            opt(grads)
            log.append(float(loss.asnumpy()))
            if not np.isfinite(log[-1]):
                raise ValueError('nonfinite loss')
            print(arm,len(log),flush=True)
        weights={k:p.asnumpy().copy() for k,p in params.items()}
        if not all(np.isfinite(x).all() and np.any(x!=init[k]) for k,x in weights.items()):
            raise ValueError('invalid weights')
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f,**weights)
        tmp.replace(dest)
        rec['arms'][arm]={'sha256':digest(dest),'loss':log}
        save_record(journal,rec)
    return rec


def run(a):
    previous,meta,paired,diag,lr,hr,spec=verify_and_assign(a)
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU',runtime_num_threads=3)
    ms.set_seed(1130)
    model,params,profile=load_base(a.project)
    if profile['folded_sha256']!=paired['spec']['folded_sha256']:
        raise ValueError('student mismatch')
    init={k:p.asnumpy().copy() for k,p in params.items()}
    mask=ms.Tensor(shifted_mask(64,64))
    training=train(a,previous,meta,paired,diag,hr,model,params,mask,spec)
    journal=a.cache/'scores.json'
    rows=json.loads(journal.read_text()) if journal.exists() else {}
    for key in spec['hold']:
        if key in rows:
            continue
        i=spec['hold_steps'][key]
        h,shallow=prefix(model,ms.Tensor(lr[i].astype(np.float32)/255),mask)
        high=image(hr[i,0,:,64:-64,64:-64].astype(np.float32)/255)
        row={}
        for arm in ('zero','fixed','selected','shuffled'):
            if arm=='zero':
                weights=init
            else:
                path=previous/'output-endpoint.npz' if arm=='fixed' else a.cache/(arm+'.npz')
                with np.load(path) as z:
                    weights=dict(z)
            for k,p in params.items():
                p.set_data(ms.Tensor(weights[k]))
            out,_=reconstruct(model,h,shallow,mask)
            row[arm]=list(map(float,metrics(high,image(out.asnumpy()[0]))))
            if not np.isfinite(row[arm]).all():
                raise ValueError((arm,key))
        rows[key]=row
        save_record(journal,rows)
        print('scored',len(rows),key,flush=True)
    save_record(a.output,{'protocol':spec,'training':training,'rows':rows})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('project','cache','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    with (args.cache/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
