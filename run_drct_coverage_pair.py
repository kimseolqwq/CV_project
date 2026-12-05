"""Compare source coverage at fixed patch count and training budget."""
import argparse
import hashlib
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn
import numpy as np
from PIL import Image

from drct_l import shifted_mask
from evaluate_set14 import metrics
from fit_drct_relation_pair import load_base
from pilot_drct_head import body
from prepare_drct_directional import configure, development, Y
from select_drct_large_teacher import digest, dump
from train_drct_directional import TrainingHead, head_state, install


VALID = tuple(f"{n:04d}" for n in range(804,895,6))
SEED = 120221


def features(model,cache,plan,bank,device):
    manifest=cache/"features.json"
    spec={"input":plan["bank_sha256"],"code":digest(Path(__file__)),"device":device,"mindspore":ms.__version__}
    state=json.loads(manifest.read_text()) if manifest.exists() else {"spec":spec,"rows":{}}
    if state["spec"]!=spec:
        raise ValueError("Cache protocol changed")
    mask=ms.Tensor(shifted_mask(64,64))
    for i,(rgb,info) in enumerate(zip(bank["lr"],plan["rows"],strict=True)):
        key=str(i)
        dest=cache/f"feature-{i:03d}.npy"
        if dest.exists() and digest(dest)==state["rows"].get(key):
            continue
        if hashlib.sha256(rgb).hexdigest()!=info["lr_sha256"]:
            raise ValueError(key)
        x=rgb.transpose(2,0,1)[None].astype(np.float32)/255
        v=body(model,x,mask,12).asnumpy()[0,:,13:-13,13:-13]
        if v.shape!=(180,38,38) or not np.isfinite(v).all():
            raise ValueError(key)
        temp=dest.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.save(f,v)
        temp.replace(dest)
        state["rows"][key]=digest(dest)
        dump(manifest,state)
        if (i+1)%8==0:
            print("cached",i+1,flush=True)
    return digest(manifest)


def train(base,cache,bank,arm,init,zero_head):
    net=TrainingHead(init,base)
    opt=nn.Adam(net.trainable_params(),learning_rate=2e-6,eps=1e-8)
    def loss(f,gt,scale):
        return ((net(f)-gt).square().mean((1,2,3))/scale).mean()
    grad=ms.value_and_grad(loss,None,opt.parameters)
    losses=[]
    batches=np.random.default_rng(SEED).permutation(bank[arm]).reshape(-1,4)
    for indices in batches:
        feat=ms.Tensor(np.stack([np.load(cache/f"feature-{i:03d}.npy") for i in indices]))
        target=ms.Tensor(((bank["hr_center"][indices]@Y)/255).astype(np.float32)[:,None])
        # Compute scales using the common frozen initial head before each batch.
        scale=(zero_head(feat)-target).square().mean((1,2,3)).clip(1/255**2,None)
        val,g=grad(feat,target,scale)
        opt(g)
        v=float(val.asnumpy())
        if not np.isfinite(v):
            raise ArithmeticError(arm)
        losses.append(v)
    state={k:getattr(net.conv,k).asnumpy() for k in init}
    target=cache/f"{arm}.npz"
    np.savez(target,**state)
    return state,{"losses":losses,"indices":batches.tolist(),"sha256":digest(target)}


def evaluate(project,cache,model,states):
    mask=ms.Tensor(shifted_mask(96,96))
    rows={}
    for k in VALID:
        lr,hr=development(project,k)
        feat=body(model,lr.transpose(2,0,1)[None].astype(np.float32)/255,mask,12)
        row={}
        for arm,state in states.items():
            install(model,state)
            pred=(model.upsample(model.conv_before_upsample(feat))+model.mean).asnumpy()[0].transpose(1,2,0)
            rgb=np.rint(np.clip(pred,0,1)*255).astype(np.uint8)
            path=cache/f"{k}-{arm}.png"
            Image.fromarray(rgb).save(path)
            row[arm]={name:list(map(float,metrics(Image.fromarray(hr[sl,sl]),Image.fromarray(rgb[sl,sl]))))
                      for name,sl in (("full",slice(None)),("center",slice(64,-64)))}
            row[arm]["prediction_sha256"]=digest(path)
        rows[k]=row
        print("scored",k,flush=True)
    pairs={}
    passes=True
    for region in ("full","center"):
        v={a:np.array([row[a][region] for row in rows.values()]) for a in states}
        pairs[region]={"means":{a:s.mean(0).tolist() for a,s in v.items()},"differences":{}}
        for a,b in (("few","zero"),("many","zero"),("many","few")):
            ds=v[a]-v[b]
            pairs[region]["differences"][a+"-"+b]={"delta":ds.mean(0).tolist(),"wins":int((ds[:,0]>0).sum())}
        d=pairs[region]["differences"]
        passes &= d["many-zero"]["delta"][0]>=.01 and d["many-zero"]["delta"][1]>=0 and d["many-zero"]["wins"]>8 and d["many-few"]["delta"][0]>0
    return rows,pairs,bool(passes)


def main(project,device):
    configure(device)
    cache=project/"runs/drct-coverage-pair"
    results=project/"CV_project/results"
    path=cache/"pairs448.npz"
    manifest=results/"drct_coverage_pair_plan.json"
    plan=json.loads(manifest.read_text())
    if digest(path)!=plan["bank_sha256"]:
        raise ValueError("Changed input bank")
    model,_,_=load_base(project)
    data=dict(np.load(path))
    cached=features(model,cache,plan,data,device)
    initial=head_state(model)
    zero_head=TrainingHead(initial,model)
    states={"zero":initial}
    logs={}
    for arm in ("few","many"):
        states[arm],logs[arm]=train(model,cache,data,arm,initial,zero_head)
    rows,summary,passes=evaluate(project,cache,model,states)
    deploy=json.loads((results/"drct_directional_student.json").read_text())["cost"]
    dump(results/"drct_coverage_pair.json",
         {"device":device,"mindspore":ms.__version__,"source_sha256":digest(Path(__file__)),
          "input_manifest_sha256":digest(manifest),"feature_manifest_sha256":cached,
          "cost":deploy,"train":logs,"rows":rows,"summary":summary,"expand":passes})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("--device",default="CPU",choices=("CPU","Ascend"))
    args=p.parse_args()
    main(args.project,args.device)
