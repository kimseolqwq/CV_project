"""Compare trainable center and four-neighbor phase corrections at equal supervision budgets."""
import argparse
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from diagnose_drct_region_readout import solution
from drct_l import DRCTLarge, reflect_pad_rgb, shifted_mask
from drct_polyphase_tail import PolyphaseTail
from evaluate_set14 import metrics
from fit_hat_phase_student import pair, read
from pilot_drct_head import body, save_record
from probe_drct_hr_residual import LUMA, phases
from region_pilot import digest, load_model


def checked(path, expected):
    if digest(path)!=expected:
        raise ValueError(path)
    return path


def increments(coef):
    weight=np.zeros((48,64,5,5))
    weight[:,:,2,2]=np.tile(coef[:64].T,(3,1))
    if len(coef)==129:
        lap=np.tile(coef[64:128].T,(3,1))
        weight[:,:,2,2]-=lap
        for y,x in ((1,2),(3,2),(2,1),(2,3)):
            weight[:,:,y,x]=lap/4
    return weight,np.tile(coef[-1],3)


def fit(p,cache):
    runs=p/'runs';results=p/'CV_project/results'
    src=runs/'drct-relation-pair'
    paired=read(results/'drct_relation_pair_cpu.json')['spec']
    meta=read(checked(src/'protocol.json',paired['protocol_sha256']))
    target_hash=read(checked(src/'targets.json',paired['teacher_index_sha256']))
    feats=runs/'drct-selective-regions/readout-features'
    feature_hash=read(checked(feats/'index.json',read(results/'drct_region_readout_source_cv.json')['features_index_sha256']))['rows']
    hat=read(results/'drct_hat_complement_cpu.json')
    stream=runs/'drct-full64/stream'
    low,high=[np.load(checked(stream/(n+'.npy'),meta['stream_sha256'][n+'.npy']),mmap_mode='r') for n in ('lr','hr')]
    xs=[];ys=[]
    for k in meta['train']:
        f=np.load(checked(feats/(k+'.npy'),feature_hash[k])).astype(float).transpose(1,2,0)
        center=f[1:-1,1:-1]
        lap=(f[:-2,1:-1]+f[2:,1:-1]+f[1:-1,:-2]+f[1:-1,2:])/4-center
        xs.append(np.column_stack((center.reshape(-1,64),lap.reshape(-1,64),np.ones(900))))
        with np.load(checked(src/(k+'.npz'),target_hash[k])) as z:
            base=z['single_rgb'].astype(float)
        hr=high[meta['steps'][k],0,:,64:-64,64:-64].astype(float)/255
        t=np.load(checked(runs/'hat-complement'/(k+'.npy'),hat['rows'][k]['sha256']))
        ys.append(np.column_stack([phases((v-base).transpose(1,2,0)@LUMA)[1:-1,1:-1].reshape(-1,16) for v in (hr,(hr+t)/2)]))
    x=np.vstack(xs);target=np.vstack(ys)
    updates={}
    for label,design in [('center',x[:,list(range(64))+[-1]]),('spatial',x)]:
        coef=solution(design.T@design,design.T@target)
        for arm,c in zip(('hr','distill'),np.split(coef,2,axis=1)):
            updates[label+'_'+arm]=increments(c)
    def norm(u):
        return np.sqrt(sum(np.sum(v*v) for v in u))
    factor=norm(updates['spatial_distill'])/norm(updates['spatial_hr'])
    updates['matched_hr']=tuple(v*factor for v in updates['spatial_hr'])
    base=checked(runs/'drct-fold-projections/upsample-interior.npz',read(results/'drct_upsample_fold_probe_cpu.json')['coefficients_sha256'])
    kernels={'zero':base}
    with np.load(base) as orig:
        for arm,(w,b) in updates.items():
            dest=cache/(arm+'.npz')
            np.savez(dest,weight=(orig['weight']+w).astype('float32'),bias=(orig['bias']+b).astype('float32'))
            kernels[arm]=dest
    return meta,hat,low,high,kernels,float(factor)


def main(p):
    cache=p/'runs/hat-spatial-student'
    cache.mkdir(exist_ok=True)
    meta,hat,low,high,kernels,factor=fit(p,cache)
    ckpt=checked(p/'runs/drct-fold-projections/teacher-folded.ckpt',read(p/'CV_project/results/drct_upsample_fold_probe_cpu.json')['folded_sha256'])
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU',runtime_num_threads=3)
    model=load_model(DRCTLarge(fold_projections=True),ckpt)
    tails={}
    for arm,path in kernels.items():
        with np.load(path) as z:
            tails[arm]=PolyphaseTail(model.upsample,model.conv_last,z['weight'],z['bias'])
    splits={'hold':meta['hold'],'valid':list(range(808,899,6)),'bsd':[2,27,52,77]}
    spec={'train':meta['train'],'splits':splits,'matched_scale':factor,'code_sha256':digest(Path(__file__)),'kernel_sha256':{k:digest(v) for k,v in kernels.items()}}
    journal=cache/'scores.json'
    rec=read(journal) if journal.exists() else {'spec':spec,'rows':{k:{} for k in splits}}
    if rec['spec']!=spec:
        raise ValueError('incompatible cache')
    for split,keys in splits.items():
        for key in keys:
            if str(key) in rec['rows'][split]:
                continue
            teacher=None
            if split=='hold':
                i=meta['steps'][key]
                rgb=low[i,0].transpose(1,2,0);ref=Image.fromarray(high[i,0,:,64:-64,64:-64].transpose(1,2,0))
                teacher=np.load(checked(p/'runs/hat-complement'/(key+'.npy'),hat['rows'][key]['sha256'])).transpose(1,2,0)
            else:
                rgb,ref=pair(p,key,split=='bsd')
            h,w=rgb.shape[:2];pad=reflect_pad_rgb(rgb)
            x=pad.transpose(2,0,1)[None].astype(np.float32)/255
            mid=model.conv_before_upsample(body(model,x,ms.Tensor(shifted_mask(*pad.shape[:2])),12))
            row={}
            for arm,tail in tails.items():
                pred=(tail(mid)+model.mean).asnumpy()[0,:,:4*h,:4*w].transpose(1,2,0)
                if split!='bsd':
                    pred=pred[64:-64,64:-64]
                if not np.isfinite(pred).all():
                    raise ValueError((key,arm))
                im=Image.fromarray(np.rint(np.clip(pred,0,1)*255).astype(np.uint8))
                row[arm]=list(map(float,metrics(ref,im)))
                if teacher is not None:
                    row[arm].append(float(np.sum(((pred.astype(float)-teacher)@LUMA)**2)))
                im.save(cache/f'{split}-{key}-{arm}.png')
            rec['rows'][split][str(key)]=row
            save_record(journal,rec)
            print(split,key,flush=True)
    save_record(p/'CV_project/results/drct_hat_spatial_student.json',rec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    main(parser.parse_args().project)
