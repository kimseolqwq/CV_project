"""Fit equal-budget HR and HR/HAT-L phase readouts and evaluate their merged deployment tails."""
import argparse
import json
from pathlib import Path

import numpy as np
import mindspore as ms
from PIL import Image

from diagnose_drct_region_readout import solution
from drct_l import DRCTLarge, reflect_pad_rgb, shifted_mask
from drct_polyphase_tail import PolyphaseTail
from evaluate_set14 import metrics
from pilot_drct_head import body, save_record
from probe_drct_hr_residual import phases, LUMA
from region_pilot import load_model, digest


def read(path):
    return json.loads(path.read_text())


def fit(project, cache):
    runs=project/'runs'
    results=project/'CV_project/results'
    paired=read(results/'drct_relation_pair_cpu.json')['spec']
    hat=read(results/'drct_hat_complement_cpu.json')
    old=runs/'drct-relation-pair'
    feat=runs/'drct-selective-regions/readout-features'
    cv=read(results/'drct_region_readout_source_cv.json')
    for file,sha in [(old/'protocol.json',paired['protocol_sha256']),(old/'targets.json',paired['teacher_index_sha256']),
                     (feat/'index.json',cv['features_index_sha256'])]:
        if digest(file)!=sha:
            raise ValueError(file)
    meta=read(old/'protocol.json')
    path=runs/'drct-full64/stream/hr.npy'
    if digest(path)!=meta['stream_sha256']['hr.npy'] or meta['train']!=hat['protocol']['splits']['train']:
        raise ValueError('training provenance mismatch')
    hrs=np.load(path,mmap_mode='r')
    gram=np.zeros((65,65));cross=np.zeros((65,32))
    for k in meta['train']:
        inputs=[feat/(k+'.npy'),runs/'hat-complement'/(k+'.npy'),old/(k+'.npz')]
        expected=[read(feat/'index.json')['rows'][k],hat['rows'][k]['sha256'],read(old/'targets.json')[k]]
        if list(map(digest,inputs))!=expected:
            raise ValueError(k)
        x=np.load(inputs[0]).reshape(64,-1).T
        x=np.column_stack((x,np.ones(len(x))))
        teacher=np.load(inputs[1]).astype(float)
        with np.load(inputs[2]) as z:
            base=z['single_rgb'].astype(float)
        hr=hrs[meta['steps'][k],0,:,64:-64,64:-64].astype(float)/255
        targets=[phases((v-base).transpose(1,2,0)@LUMA).reshape(-1,16) for v in (hr,(hr+teacher)/2)]
        gram+=x.T@x
        cross+=x.T@np.column_stack(targets)
    regression=solution(gram,cross)
    archive=runs/'drct-fold-projections/upsample-interior.npz'
    probe=read(results/'drct_upsample_fold_probe_cpu.json')
    if digest(archive)!=probe['coefficients_sha256']:
        raise ValueError(archive)
    kernels={'zero':archive}
    with np.load(archive) as z:
        for name,coef in zip(('hr','hat_hr'),np.split(regression,2,axis=1)):
            weights=z['weight'].copy()
            weights[:,:,2,2]+=np.tile(coef[:-1].T,(3,1))
            bias=(z['bias']+np.tile(coef[-1],3)).astype('float32')
            kernels[name]=cache/(name+'.npz')
            np.savez(kernels[name],weight=weights,bias=bias)
    return kernels


def pair(project,key,whole):
    if whole:
        directory=project/'data/BSD100/image_SRF_4'
        paths=[directory/f'img_{key:03d}_SRF_4_{s}.png' for s in ('LR','HR')]
    else:
        directory=project/'data/DIV2K'
        paths=[directory/f'DIV2K_valid_LR_bicubic/X4/{key:04d}x4.png',directory/f'DIV2K_valid_HR/{key:04d}.png']
    low,high=[np.array(Image.open(path).convert('RGB')) for path in paths]
    if not whole:
        y,x=[((n-64)//32)*16 for n in low.shape[:2]]
        low=low[y:y+64,x:x+64]
        high=high[4*y+64:4*y+192,4*x+64:4*x+192]
    return low,Image.fromarray(high)


def main(project):
    cache=project/'runs/hat-phase-student'
    cache.mkdir(exist_ok=True)
    kernels=fit(project,cache)
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target='CPU',runtime_num_threads=3)
    weight=project/'runs/drct-fold-projections/teacher-folded.ckpt'
    if digest(weight)!=read(project/'CV_project/results/drct_upsample_fold_probe_cpu.json')['folded_sha256']:
        raise ValueError(weight)
    model=load_model(DRCTLarge(fold_projections=True),weight)
    tails={}
    for arm,path in kernels.items():
        with np.load(path) as z:
            tails[arm]=PolyphaseTail(model.upsample,model.conv_last,z['weight'],z['bias'])
    spec={'device':'CPU','code_sha256':digest(Path(__file__)),'kernels':{k:digest(p) for k,p in kernels.items()},
          'folded_sha256':digest(weight),'valid':list(range(807,898,6)),'bsd':[1,26,51,76]}
    journal=cache/'scores.json'
    rec=read(journal) if journal.exists() else {'spec':spec,'rows':{'valid':{},'bsd':{}}}
    if rec['spec']!=spec:
        raise ValueError('cache mismatch')
    for split in ('valid','bsd'):
        for key in spec[split]:
            if str(key) in rec['rows'][split]:
                continue
            low,ref=pair(project,key,split=='bsd')
            h,w=low.shape[:2];padded=reflect_pad_rgb(low)
            x=padded.transpose(2,0,1)[None].astype(np.float32)/255
            mid=model.conv_before_upsample(body(model,x,ms.Tensor(shifted_mask(*padded.shape[:2])),12))
            row={}
            for arm,tail in tails.items():
                pred=(tail(mid)+model.mean).asnumpy()[0,:,:4*h,:4*w].transpose(1,2,0)
                if split=='valid':
                    pred=pred[64:-64,64:-64]
                if not np.isfinite(pred).all():
                    raise ValueError((key,arm))
                im=Image.fromarray(np.rint(np.clip(pred,0,1)*255).astype(np.uint8))
                row[arm]=list(map(float,metrics(ref,im)))
                im.save(cache/f'{split}-{key}-{arm}.png')
            rec['rows'][split][str(key)]=row
            save_record(journal,rec)
            print(split,key,flush=True)
    save_record(project/'CV_project/results/drct_hat_phase_student.json',rec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    main(parser.parse_args().project)
