"""Compare output distillation and added spatial-relation distillation at a fixed endpoint."""
import argparse
import fcntl
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn, ops
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from prepare_drct_relation_pair import DEPTHS, DIRECTIONS
from probe_drct_normalized_y import image, Y
from region_pilot import digest, load_model


def load_base(project):
    runs=project/'runs'
    results=project/'CV_project/results'
    profile=json.loads((results/'drct_projection_fold_cpu.json').read_text())
    probe=json.loads((results/'drct_upsample_fold_probe_cpu.json').read_text())
    ckpt=runs/'drct-fold-projections/teacher-folded.ckpt'
    kernel=runs/'drct-fold-projections/upsample-interior.npz'
    if digest(ckpt)!=profile['folded_sha256'] or probe['folded_sha256']!=profile['folded_sha256'] or digest(kernel)!=probe['coefficients_sha256']:
        raise ValueError('unverified student weights')
    model=install_polyphase_tail(load_model(DRCTLarge(fold_projections=True),ckpt),kernel)
    params={}
    for d in DEPTHS:
        fc=model.layers[d-1].blocks[-1].fc2
        params.update({f'g{d}_w':fc.weight,f'g{d}_b':fc.bias})
    train_ids={id(t) for t in params.values()}
    for var in model.get_parameters():
        var.requires_grad=id(var) in train_ids
    return model,params,profile


def prefix(model,low,mask):
    shallow=model.conv_first(low-model.mean)
    h=model.patch_norm(shallow.transpose(0,2,3,1))
    for group in model.layers[:5]:
        h=group(h,model.indices,mask)
    return h,shallow


def edge_maps(h):
    h=h[:,16:-16,16:-16]
    unit=h/ops.sqrt(ops.sum(h*h,dim=-1,keepdim=True)+1e-12)
    horizontal=ops.sum(unit[:,:,:-1]*unit[:,:,1:],dim=-1)
    vertical=ops.sum(unit[:,:-1]*unit[:,1:],dim=-1)
    return horizontal,vertical


def reconstruct(model,h,shallow,mask):
    edges=()
    for d in range(6,13):
        h=model.layers[d-1](h,model.indices,mask)
        if d in DEPTHS:
            edges+=edge_maps(h)
    features=model.conv_after_body(model.norm(h).transpose(0,3,1,2))+shallow
    rgb=model.upsample(model.conv_before_upsample(features))+model.mean
    return rgb[:,:,64:-64,64:-64],edges


def prepare_prefix(a,model,meta,low,mask,fold_sha):
    folder=a.cache/('prefix' if a.device=='CPU' else 'prefix-ascend')
    folder.mkdir(exist_ok=True)
    path=folder/'index.json'
    source={'folded_sha256':fold_sha,'lr_sha256':meta['stream_sha256']['lr.npy'],
            'assignment_sha256':digest(a.cache/'protocol.json')}
    journal=json.loads(path.read_text()) if path.exists() else {'source':source,'rows':{}}
    if journal['source']!=source:
        raise ValueError('different prefix inputs')
    for key,step in meta['steps'].items():
        dest=folder/(key+'.npz')
        if dest.exists() and digest(dest)==journal['rows'].get(key):
            continue
        x=ms.Tensor(low[step].astype(np.float32)/255)
        h,shallow=prefix(model,x,mask)
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f,h=h.asnumpy(),shallow=shallow.asnumpy())
        tmp.replace(dest)
        journal['rows'][key]=digest(dest)
        save_record(path,journal)
    return folder


def cases_from_cache(a,meta,folder,high,refs):
    cases={}
    for key,step in meta['steps'].items():
        path=a.cache/(key+'.npz')
        if digest(path)!=refs[key]:
            raise ValueError(path)
        with np.load(folder/(key+'.npz')) as pre, np.load(path) as t:
            gt=high[step,:, :,64:-64,64:-64].astype(np.float32)/255
            edges=tuple(ms.Tensor(t[f'four_g{d}_{direction}'][None]) for d in DEPTHS for direction in DIRECTIONS)
            cases[key]=(ms.Tensor(pre['h']),ms.Tensor(pre['shallow']),ms.Tensor(gt),ms.Tensor(t['four_rgb'][None]),*edges)
    return cases


def loss_vector(model,mask,ycoef,case):
    h,shallow,gt,rgb,*target=case
    pred,edges=reconstruct(model,h,shallow,mask)
    hr=ops.mean(ops.abs(pred-gt))
    brightness=ops.sum((pred-rgb)*ycoef,dim=1)
    terms=[hr,ops.mean(brightness**2)]
    terms.extend(ops.mean((x-y)**2) for x,y in zip(edges,target))
    return ops.stack(terms),pred


def measure(model,mask,ycoef,keys,cases):
    rows={}
    for key in keys:
        losses,sr=loss_vector(model,mask,ycoef,cases[key])
        high=cases[key][2].asnumpy()[0]
        vals=losses.asnumpy()
        scores=metrics(image(high),image(sr.asnumpy()[0]))
        if not np.isfinite(vals).all() or not np.isfinite(scores).all():
            raise ValueError(key)
        rows[key]={'psnr':float(scores[0]),'ssim':float(scores[1]),'loss':vals.tolist()}
    return rows


def run(a):
    meta=json.loads((a.cache/'protocol.json').read_text())
    keys=meta['train']+meta['hold']
    if len(set(keys))!=28 or len(meta['train'])!=16:
        raise ValueError('invalid source split')
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target=a.device)
    if a.device=='CPU':
        ms.set_context(runtime_num_threads=3)
    ms.set_seed(1130)
    model,params,profile=load_base(a.project)
    if profile['original_sha256']!=meta['teacher_sha256']:
        raise ValueError('teacher/student origin mismatch')
    stream=a.project/'runs/drct-full64/stream'
    for name,h in meta['stream_sha256'].items():
        if digest(stream/name)!=h:
            raise ValueError(name)
    low,high=(np.load(stream/(s+'.npy'),mmap_mode='r') for s in ('lr','hr'))
    mask=ms.Tensor(shifted_mask(64,64))
    folder=prepare_prefix(a,model,meta,low,mask,profile['folded_sha256'])
    if a.prefix_only:
        return
    refs=json.loads((a.cache/'targets.json').read_text())
    if set(refs)!=set(keys):
        raise ValueError('incomplete teacher cache')
    cases=cases_from_cache(a,meta,folder,high,refs)
    ycoef=ms.Tensor(Y.reshape(1,3,1,1))
    suffix='' if a.device=='CPU' else '-ascend'
    spec={'device':a.device,'mindspore':ms.__version__,'code_sha256':digest(Path(__file__)),'protocol_sha256':digest(a.cache/'protocol.json'),
          'teacher_index_sha256':digest(a.cache/'targets.json'),'prefix_index_sha256':digest(folder/'index.json'),
          'folded_sha256':profile['folded_sha256'],'lr':2e-5,'train':meta['train'],'hold':meta['hold'],
          'trained_parameters':sum(p.size for p in params.values()),'parameter_names':[p.name for p in params.values()],
          'loss_order':['HR RGB L1','teacher Y MSE','g6 horizontal','g6 vertical','g12 horizontal','g12 vertical']}
    journal=a.cache/('fit'+suffix+'.json')
    rec=json.loads(journal.read_text()) if journal.exists() else {'spec':spec,'arms':{}}
    if rec['spec']!=spec:
        raise ValueError('different experiment')
    if 'zero' not in rec['arms']:
        rec['arms']['zero']={'rows':measure(model,mask,ycoef,keys,cases)}
        save_record(journal,rec)
    zero=rec['arms']['zero']['rows']
    raw=np.mean([zero[k]['loss'] for k in meta['train']],axis=0)
    scales=ms.Tensor(np.maximum(raw,1e-12).astype(np.float32))
    rec['train_scales']=scales.asnumpy().tolist()
    init={k:p.asnumpy().copy() for k,p in params.items()}
    gradient_path=a.cache/('initial-output-gradient'+suffix+'.npz')
    for arm,use_rel in (('output',False),('relation',True)):
        dest=a.cache/(arm+suffix+'-endpoint.npz')
        have_gradient=use_rel or (gradient_path.exists() and digest(gradient_path)==rec.get('initial_output_gradient_sha256'))
        if arm in rec['arms'] and dest.exists() and digest(dest)==rec['arms'][arm]['sha256'] and have_gradient:
            continue
        for k,p in params.items():
            p.set_data(ms.Tensor(init[k]))
        optimizer=nn.Adam(list(params.values()),learning_rate=2e-5)
        def objective(*case):
            raw_loss,_=loss_vector(model,mask,ycoef,case)
            v=raw_loss/scales
            loss=v[0]+v[1]
            if use_rel:
                loss=loss+ops.mean(v[2:])
            return loss
        grad=ms.value_and_grad(objective,None,optimizer.parameters)
        losses=[]
        for idx,key in enumerate(meta['train'],1):
            loss,grads=grad(*cases[key])
            if idx==1:
                # Both arms have identical weights and input at this update.
                initial_grad={k:g.asnumpy().astype(np.float64) for k,g in zip(params,grads)}
                if not use_rel:
                    tmp=gradient_path.with_suffix('.tmp')
                    with tmp.open('wb') as f:
                        np.savez(f,**initial_grad)
                    tmp.replace(gradient_path)
                    rec['initial_output_gradient_sha256']=digest(gradient_path)
                else:
                    alignment={}
                    with np.load(gradient_path) as base:
                        for depth in DEPTHS:
                            names=[f'g{depth}_w',f'g{depth}_b']
                            b=np.concatenate([base[k].ravel() for k in names])
                            extra=np.concatenate([initial_grad[k].ravel() for k in names])-b
                            nb,nr=np.linalg.norm(b),np.linalg.norm(extra)
                            alignment[str(depth)]={'base_norm':float(nb),'extra_norm':float(nr),
                                                   'cosine':float(b@extra/(nb*nr)) if nb*nr>0 else None}
                    rec['first_step_gradient']={'source':key,'by_depth':alignment}
            optimizer(grads)
            v=float(loss.asnumpy())
            if not np.isfinite(v):
                raise ValueError((arm,key))
            losses.append(v)
            print(arm,idx,key,v,flush=True)
        arrays={k:p.asnumpy().copy() for k,p in params.items()}
        if not all(np.isfinite(x).all() for x in arrays.values()) or not all(np.any(x!=init[k]) for k,x in arrays.items()):
            raise ValueError('invalid endpoint')
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f,**arrays)
        tmp.replace(dest)
        rec['arms'][arm]={'rows':measure(model,mask,ycoef,keys,cases),'training_losses':losses,'sha256':digest(dest)}
        save_record(journal,rec)
    save_record(a.output,rec)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('project','cache','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--prefix-only',action='store_true')
    p.add_argument('--device',choices=('CPU','Ascend'),default='CPU')
    a=p.parse_args()
    with (a.cache/'.fit-lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
