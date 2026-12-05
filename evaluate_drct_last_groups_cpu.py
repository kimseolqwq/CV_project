"""Evaluate registered last-three-group endpoints with bounded CPU inference memory."""
import argparse
import json
from pathlib import Path

import mindspore as ms
from mindspore import ops
import numpy as np
from PIL import Image

from drct_l import WINDOW, partition, reflect_pad_rgb, shift_windows, shifted_mask, unpartition
from evaluate_set14 import metrics
from finetune_drct_last_groups import ARMS, CROPS, FULL, apply, parameter_groups, prefix, suffix
from fit_drct_relation_pair import load_base
from prepare_drct_directional import configure, development
from probe_drct_true_rotation_fusion import pair
from select_drct_large_teacher import digest, dump


def windows(block,tokens,indices,mask):
    """Attention windows are independent once the global shifted mask is assigned."""
    size=24
    result=np.empty(tokens.shape,np.float32)
    for first in range(0,len(result),size):
        last=min(first+size,len(result))
        local_mask=mask[first:last] if mask is not None else None
        result[first:last]=block.attn(tokens[first:last],indices,local_mask).asnumpy()
    return ms.Tensor(result)


def run_block(block,x,indices,mask):
    norm=block.norm1(x)
    if block.shifted:
        norm=shift_windows(norm,WINDOW//2)
    mixed=unpartition(windows(block,partition(norm),indices,mask if block.shifted else None),x.shape)
    if block.shifted:
        mixed=shift_windows(mixed,-WINDOW//2)
    residual=x+mixed
    n,h,w,c=residual.shape
    width=block.fc2.weight.shape[0]
    output=np.empty((n,h,w,width),np.float32)
    for lo in range(0,h,16):
        hi=min(lo+16,h)
        r=residual[:,lo:hi]
        skip=r if block.skip_projection is None else block.skip_projection(r)
        output[:,lo:hi]=(skip+block.fc2(block.act(block.fc1(block.norm2(r))))).asnumpy()
    return ms.Tensor(output)


def run_groups(model,h,mask,start,stop):
    for layer in model.layers[start:stop]:
        x=h
        for i,block in enumerate(layer.blocks):
            out=run_block(block,x,model.indices,mask)
            if i<4:
                x=ops.concat((x,layer.act(out)),axis=-1)
        h=h+.2*out
        # Materialize after each group to bound queued intermediates.
        h=ms.Tensor(h.asnumpy())
    return h


def evaluate_full(project,cache,model,training,init,params):
    fp=cache/"predictions.json"
    rows=json.loads(fp.read_text())
    assert set(rows["crop"])==set(CROPS)
    outcomes=rows.setdefault("full",{})
    endpoints={"zero":init}
    for a in ARMS[1:]:
        path=cache/f"{a}.npz"
        if digest(path)!=training["arms"][a]["sha256"]:
            raise ValueError(path)
        with np.load(path) as z:
            endpoints[a]={**init,**dict(z)}
    # Independent split, held at the original spatial extent.
    for k in FULL:
        if k in outcomes:
            continue
        lr,hr=pair(project/"data/DIV2K",k,0)
        padded=reflect_pad_rgb(lr)
        h,w=lr.shape[:2]
        x=ms.Tensor(padded.transpose(2,0,1)[None].astype(np.float32)/255)
        mask=ms.Tensor(shifted_mask(*padded.shape[:2]))
        s=model.conv_first(x-model.mean)
        initial=model.patch_norm(s.transpose(0,2,3,1))
        common=run_groups(model,initial,mask,0,9)
        result={}
        for a,state in endpoints.items():
            apply(params,state)
            features=run_groups(model,common,mask,9,12)
            residual=model.conv_after_body(model.norm(features).transpose(0,3,1,2))+s
            out=model.upsample(model.conv_before_upsample(residual))+model.mean
            rgb=out.asnumpy()[0,:,:4*h,:4*w].transpose(1,2,0)
            if not np.isfinite(rgb).all():
                raise ValueError(k)
            image=Image.fromarray(np.rint(255*np.clip(rgb,0,1)).astype(np.uint8))
            path=cache/f"full-{k}-{a}.png"
            image.save(path)
            result[a]={"full":list(map(float,metrics(Image.fromarray(hr),image))),"sha256":digest(path)}
            print("scored",k,a,flush=True)
        outcomes[k]=result
        dump(fp,rows)
    return rows


def verify_equivalence(project,model):
    peaks={}
    for k,lr_shape in (("0801",(96,96)),("0811",(80,112))):
        lr,_=development(project,k)
        if lr_shape!=(96,96):
            lr,_=pair(project/"data/DIV2K",k,0)
            lr=lr[:lr_shape[0],:lr_shape[1]]
        x=ms.Tensor(lr.transpose(2,0,1)[None].astype(np.float32)/255)
        mask=ms.Tensor(shifted_mask(*lr.shape[:2]))
        a,b=prefix(model,x,mask)
        original=suffix(model,a,b,mask).asnumpy()
        s=model.conv_first(x-model.mean)
        h=run_groups(model,model.patch_norm(s.transpose(0,2,3,1)),mask,0,12)
        f=model.conv_after_body(model.norm(h).transpose(0,3,1,2))+s
        actual=(model.upsample(model.conv_before_upsample(f))+model.mean).asnumpy()
        peak=float(np.max(np.abs(actual-original)))
        if peak>1e-5:
            raise AssertionError((k,peak))
        peaks[k]=peak
        print("parity",k,peak,flush=True)
    return peaks


def summarize(records):
    comparisons={}
    eligible=set(ARMS[2:])
    for split,regions in (("crop",("full","center")),("full",("full",))):
        for region in regions:
            data={a:np.array([row[a][region] for row in records[split].values()]) for a in ARMS}
            pairs={}
            ix=np.random.default_rng(120304).integers(len(data["zero"]),size=(20000,len(data["zero"])))
            for a,b in [(a,"zero") for a in ARMS[1:]]+[("groups_hr","head_hr"),("groups_teacher","groups_hr")]:
                diff=data[a]-data[b]
                psnr,ssim=diff.mean(0)
                wins=int((diff[:,0]>0).sum())
                pairs[f"{a}-{b}"]={"delta":[psnr,ssim],"wins":wins,
                                    "psnr_ci95":np.quantile(diff[ix,0].mean(1),[.025,.975]).tolist()}
                if b=="zero" and (psnr<.01 or ssim<0 or wins<=len(diff)//2):
                    eligible.discard(a)
            comparisons[f"{split}-{region}"]={"mean":{a:v.mean(0).tolist() for a,v in data.items()},"pairs":pairs}
    return comparisons,sorted(eligible)


def main(project,verify_only):
    configure("CPU")
    model,_,_=load_base(project)
    resultdir=project/"CV_project/results"
    cache=project/"runs/drct-last-three-finetune"
    parity=verify_equivalence(project,model)
    if verify_only:
        return
    training=json.loads((cache/"training.json").read_text())
    _,_,params=parameter_groups(model)
    init={k:p.asnumpy().copy() for k,p in params.items()}
    records=evaluate_full(project,cache,model,training,init,params)
    summary,eligible=summarize(records)
    dump(resultdir/"drct_last_three_finetune.json",
         {"train":training,"rows":records,"summary":summary,"eligible":eligible,
          "cost":json.loads((resultdir/"drct_directional_student.json").read_text())["cost"],
          "full_eval":{"mode":"same global attention partition and mask, split window batches and MLP rows",
                       "parity_max_abs":parity,"code_sha256":digest(Path(__file__))}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    main(a.project,a.verify_only)
