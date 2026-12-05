"""Train-only, leave-one-source-out phase readout for three fixed teacher correction fields."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import shifted_mask
from fit_drct_relation_pair import load_base
from pilot_drct_head import save_record
from probe_drct_hr_residual import phases
from probe_drct_normalized_y import Y
from region_pilot import digest


def solution(gram,cross):
    a=gram.copy()
    centered=a[:-1,:-1]-np.outer(a[:-1,-1],a[-1,:-1])/a[-1,-1]
    lam=.1*np.trace(centered)/len(centered)
    a[:-1,:-1]+=np.eye(len(centered))*lam
    return np.linalg.solve(a,cross)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project','cache','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    current=a.cache
    source=a.project/'runs/drct-relation-pair'
    result=a.project/'CV_project/results/drct_region_distill_cpu.json'
    r=json.loads(result.read_text())
    protocol=r['protocol']
    pair=a.project/'CV_project/results/drct_relation_pair_cpu.json'
    if digest(pair)!=protocol['pair_sha256']:
        raise ValueError('different paired experiment')
    previous=json.loads(pair.read_text())['spec']
    for file,field in [('targets.json','teacher_index_sha256'),('prefix/index.json','prefix_index_sha256')]:
        if digest(source/file)!=previous[field]:
            raise ValueError(file)
    prefix_hash=json.loads((source/'prefix/index.json').read_text())['rows']
    target_hash=json.loads((source/'targets.json').read_text())
    folder=current/'readout-features'
    folder.mkdir(exist_ok=True)
    idx=folder/'index.json'
    meta={'pair':protocol['pair_sha256'],'program':digest(Path(__file__)),'region_result':digest(result)}
    journal=json.loads(idx.read_text()) if idx.exists() else {'source':meta,'rows':{}}
    if meta!=journal['source']:
        raise ValueError('incompatible feature cache')
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU',runtime_num_threads=3)
    model,_,_=load_base(a.project)
    attention_mask=ms.Tensor(shifted_mask(64,64))
    keys=protocol['train']
    features=[];targets=[]
    for key in keys:
        original=source/'prefix'/(key+'.npz')
        teacher=source/(key+'.npz')
        if digest(original)!=prefix_hash[key] or digest(teacher)!=target_hash[key]:
            raise ValueError(key)
        dest=folder/(key+'.npy')
        if not dest.exists() or journal['rows'].get(key)!=digest(dest):
            with np.load(original) as z:
                h,skip=ms.Tensor(z['h']),ms.Tensor(z['shallow'])
            for d in range(5,12):
                h=model.layers[d](h,model.indices,attention_mask)
            body=model.conv_after_body(model.norm(h).transpose(0,3,1,2))+skip
            f=model.conv_before_upsample(body).asnumpy()[0,:,16:-16,16:-16]
            tmp=dest.with_suffix('.tmp')
            with tmp.open('wb') as stream:
                np.save(stream,f)
            tmp.replace(dest)
            journal['rows'][key]=digest(dest)
            save_record(idx,journal)
        f=np.load(dest).reshape(64,-1).T
        if f.shape!=(1024,64) or not np.isfinite(f).all():
            raise ValueError(key)
        features.append(np.column_stack((f,np.ones(1024))))
        with np.load(teacher) as z:
            dy=(z['four_rgb'].astype(np.float64)-z['single_rgb']).transpose(1,2,0)@Y.astype(np.float64)
        all_phases=phases(dy)
        pieces=[all_phases]
        for arm in ('selected','shuffled'):
            block=np.array(r['training']['regions'][key][arm],bool).reshape(4,4)
            pieces.append(all_phases*np.repeat(np.repeat(block,8,0),8,1)[:,:,None])
        targets.append(np.concatenate(pieces,axis=-1).reshape(1024,48))
    grams=np.array([x.T@x for x in features])
    crosses=np.array([x.T@y for x,y in zip(features,targets)])
    gram,cross=grams.sum(0),crosses.sum(0)
    pooled=solution(gram,cross)
    out={'region_result_sha256':digest(result),'features_index_sha256':digest(idx),'train':keys,'arms':['fixed','selected','shuffled'],
         'ridge_scale':.1,'rows':{}}
    for k,x,y,g,c in zip(keys,features,targets,grams,crosses):
        held=solution(gram-g,cross-c)
        row={}
        for arm,e in [('zero',y),('fit',y-x@pooled),('leave_one_out',y-x@held)]:
            row[arm]=np.sum(e.reshape(-1,3,16)**2,axis=(0,2)).tolist()
        out['rows'][k]=row
    save_record(a.output,out)


if __name__=='__main__':
    main()
