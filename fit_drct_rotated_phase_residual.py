"""Fit phase-specific two-view residuals on frozen single-view features."""
import json
import argparse
import hashlib
from pathlib import Path

import mindspore as ms
from mindspore import ops
import numpy as np
from PIL import Image

from drct_l import shifted_mask
from evaluate_set14 import metrics
from fit_drct_relation_pair import load_base
from pilot_drct_head import body
from prepare_drct_directional import Y, configure, development
from probe_drct_hr_residual import phases
from select_drct_large_teacher import digest, dump

VALID = tuple(f"{i:04d}" for i in range(809,900,6))
ARMS = ("zero","hr","ensemble","ac")


def samples(project,cache,model):
    folder=project/"runs/drct-coverage-pair"
    plan=json.loads((project/"CV_project/results/drct_coverage_pair_plan.json").read_text())
    bank=folder/"pairs448.npz"
    fidx=folder/"features.json"
    features=json.loads(fidx.read_text())
    if digest(bank)!=plan["bank_sha256"] or features["spec"]["input"]!=plan["bank_sha256"]:
        raise ValueError("Changed coverage cache")
    train=list(plan["many_256x1"][:32])
    assert set(train)<=set(plan["few_64x4"])
    assert len({plan["rows"][i]["source"] for i in train})==len(train)
    spec={"bank":digest(bank),"features":digest(fidx),"ids":train,"code":digest(Path(__file__))}
    manifest=cache/"samples.json"
    state=json.loads(manifest.read_text()) if manifest.exists() else {"spec":spec,"rows":{}}
    if state["spec"]!=spec:
        raise ValueError("Changed sample protocol")
    data=dict(np.load(bank))
    ymean=model.mean
    mask=ms.Tensor(shifted_mask(64,64))
    interior=model.upsample.interior[0]
    kernel=interior.weight.asnumpy().reshape(3,4,4,64,5,5)[:,::-1,::-1,: ,::-1,::-1]
    bias=interior.bias.asnumpy().reshape(3,4,4)[:,::-1,::-1]
    rw=ms.Tensor(kernel.copy().reshape(48,64,5,5))
    rb=ms.Tensor(bias.copy().reshape(1,48,1,1))
    for i in train:
        file=cache/f"{i:03d}.npz"
        if file.exists() and digest(file)==state["rows"].get(str(i)):
            continue
        f=folder/f"feature-{i:03d}.npy"
        if digest(f)!=features["rows"][str(i)]:
            raise ValueError(f)
        orig=model.conv_before_upsample(ms.Tensor(np.load(f)[None]))[:,:,1:-1,1:-1]
        zero=model.upsample.interior(orig)+ymean
        turned=data["lr"][i,::-1,::-1].transpose(2,0,1)[None].astype(np.float32)/255
        rotated=model.conv_before_upsample(body(model,turned,mask,12))
        aligned=ops.flip(rotated[:,:,14:-14,14:-14],(2,3))
        conjugated=ops.pixel_shuffle(ops.conv2d(aligned,rw)+rb,4)+ymean
        if i==train[0]:
            exact=ops.flip(model.upsample(rotated)+ymean,(2,3))[:,:,64:-64,64:-64]
            np.testing.assert_allclose(exact.asnumpy(),conjugated.asnumpy(),atol=1e-5,rtol=0)
        data0=zero.asnumpy()[0].transpose(1,2,0)
        data1=conjugated.asnumpy()[0].transpose(1,2,0)
        tmp=file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f,feat=orig.asnumpy()[0],zero=data0,ensemble=(data0+data1)*.5,hr=data["hr_center"][i])
        tmp.replace(file)
        state["rows"][str(i)]=digest(file)
        dump(manifest,state)
        print("cached",i,flush=True)
    return [cache/f"{i:03d}.npz" for i in train]


def fit(files):
    gram=np.zeros((193,193))
    cross=np.zeros((193,48))
    train=[]
    for file in files:
        with np.load(file) as z:
            f=z["feat"].astype(np.float64)
            h=(z["hr"].astype(np.float64)/255-z["zero"])@Y
            t=(z["ensemble"].astype(np.float64)-z["zero"])@Y
        c=f[:,2:-2,2:-2]
        hx=(f[:,2:-2,1:-3]+f[:,2:-2,3:-1])*.5-c
        vy=(f[:,1:-3,2:-2]+f[:,3:-1,2:-2])*.5-c
        x=np.concatenate((c,hx,vy)).reshape(192,-1).T
        x=np.column_stack((x,np.ones(len(x))))
        h=phases(h).reshape(-1,16)
        t=phases(t).reshape(-1,16)
        dc=t.mean(1,keepdims=True)
        target=np.column_stack((h,t,t-dc))
        coeff=1/(len(x)*max(float(np.mean(h*h)),1/255**2))
        gram+=coeff*(x.T@x)
        cross+=coeff*(x.T@target)
        train.append({"target_energy":float(np.mean(t*t)),"zero_mean_energy":float(np.mean((t-dc)**2)),
                      "teacher_gain":float(10*np.log10(np.mean(h*h)/np.mean((h-t)**2)))})
    centered=gram[:-1,:-1]-np.outer(gram[:-1,-1],gram[-1,:-1])/gram[-1,-1]
    ridge=.1*np.trace(centered)/len(centered)
    gram[:-1,:-1]+=ridge*np.eye(len(centered))
    coeff=np.linalg.solve(gram,cross)
    return dict(zip(ARMS[1:],np.split(coeff,3,axis=1))),train,float(ridge)


def merged(weight,bias,coef):
    if coef is None:
        return weight.copy(),bias.copy()
    w,b=weight.copy(),bias.copy()
    parts=[np.tile(x.T/Y.sum(),(3,1)) for x in np.split(coef[:-1],3)]
    c,h,v=parts
    w[:,:,2,2]+=c-h-v
    w[:,:,2,1]+=h*.5
    w[:,:,2,3]+=h*.5
    w[:,:,1,2]+=v*.5
    w[:,:,3,2]+=v*.5
    b+=np.tile(coef[-1]/Y.sum(),3)
    return w,b


def evaluate(project,cache,model,parameters):
    interior=model.upsample.interior[0]
    weight,bias=interior.weight.asnumpy(),interior.bias.asnumpy()
    merged_params={a:merged(weight,bias,parameters.get(a)) for a in ARMS}
    sd={}
    for arm,(w,b) in merged_params.items():
        path=cache/f"{arm}-weights.npz"
        np.savez(path,weight=w,bias=b)
        sd[arm]=digest(path)
    mask=ms.Tensor(shifted_mask(96,96))
    rows={}
    for key in VALID:
        lr,hr=development(project,key)
        x=lr.transpose(2,0,1)[None].astype(np.float32)/255
        feat=model.conv_before_upsample(body(model,x,mask,12))
        rows[key]={}
        for arm,(w,b) in merged_params.items():
            interior.weight.set_data(ms.Tensor(w))
            interior.bias.set_data(ms.Tensor(b))
            pred=(model.upsample(feat)+model.mean).asnumpy()[0].transpose(1,2,0)
            rgb=np.rint(np.clip(pred,0,1)*255).astype(np.uint8)
            path=cache/f"{key}-{arm}.png"
            Image.fromarray(rgb).save(path)
            rows[key][arm]={r:list(map(float,metrics(Image.fromarray(hr[s,s]),Image.fromarray(rgb[s,s]))))
                            for r,s in (("full",slice(None)),("center",slice(64,-64)))}
            rows[key][arm]["prediction_sha256"]=digest(path)
        print("scored",key,flush=True)
    comparisons={}
    eligible=set(ARMS[2:])
    for region in ("full","center"):
        data={a:np.array([row[a][region] for row in rows.values()]) for a in ARMS}
        pairs={}
        for a,b in [(a,"zero") for a in ARMS[1:]]+[(a,"hr") for a in ARMS[2:]]:
            delta=data[a]-data[b]
            psnr,ssim=delta.mean(0)
            wins=int((delta[:,0]>0).sum())
            pairs[a+"-"+b]={"mean":[psnr,ssim],"wins":wins}
            if (b=="zero" and (psnr<.01 or ssim<0 or wins<=8)) or (b=="hr" and psnr<=0):
                eligible.discard(a)
        comparisons[region]={"means":{a:v.mean(0).tolist() for a,v in data.items()},"pairs":pairs}
    return rows,sd,comparisons,sorted(eligible)


def main(project):
    configure("CPU")
    model,_,_=load_base(project)
    cache=project/"runs/drct-rotated-phase-student"
    cache.mkdir(parents=True,exist_ok=True)
    files=samples(project,cache,model)
    params,train,ridge=fit(files)
    rows,weights,summary,eligible=evaluate(project,cache,model,params)
    dump(project/"CV_project/results/drct_rotated_phase_student.json",
         {"source_sha256":digest(Path(__file__)),"sample_manifest_sha256":digest(cache/"samples.json"),
          "training":train,"ridge":ridge,"weights":weights,"summary":summary,"eligible":eligible,"rows":rows})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    main(p.parse_args().project)
