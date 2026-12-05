"""Compare matched reconstruction-head and last-three-group fine-tuning."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from drct_l import reflect_pad_rgb, shifted_mask
from evaluate_set14 import metrics
from fit_drct_relation_pair import load_base
from prepare_drct_directional import configure, development, Y
from probe_drct_true_rotation_fusion import pair
from select_drct_large_teacher import digest, dump

CROPS = tuple(f"{n:04d}" for n in range(801,901,11))
FULL = ("0811","0841","0871","0891")
ARMS = ("zero","head_hr","groups_hr","groups_teacher")


def prefix(model,x,mask):
    s=model.conv_first(x-model.mean)
    h=model.patch_norm(s.transpose(0,2,3,1))
    for layer in model.layers[:9]:
        h=layer(h,model.indices,mask)
    return h,s


def suffix(model,h,s,mask):
    for layer in model.layers[9:]:
        h=layer(h,model.indices,mask)
    f=model.conv_after_body(model.norm(h).transpose(0,3,1,2))+s
    return model.upsample(model.conv_before_upsample(f))+model.mean


def prefix_cache(project,cache,model,spec):
    runs=project/"runs"
    source=runs/"drct-rotated-phase-student"
    phase=json.loads((source/"samples.json").read_text())
    result=json.loads((project/"CV_project/results/drct_rotated_phase_student.json").read_text())
    bank=runs/"drct-coverage-pair/pairs448.npz"
    if digest(source/"samples.json")!=result["sample_manifest_sha256"] or digest(bank)!=phase["spec"]["bank"]:
        raise ValueError("Changed source labels")
    manifest=cache/"prefix.json"
    state=json.loads(manifest.read_text()) if manifest.exists() else {"spec":spec,"rows":{}}
    if state["spec"]!=spec:
        raise ValueError("Changed prefix protocol")
    data=dict(np.load(bank))
    mask=ms.Tensor(shifted_mask(64,64))
    output=[]
    for i in phase["spec"]["ids"]:
        name=str(i)
        target=source/f"{i:03d}.npz"
        if digest(target)!=phase["rows"][name]:
            raise ValueError(target)
        location=cache/f"prefix-{i:03d}.npz"
        if not location.exists() or digest(location)!=state["rows"].get(name):
            x=ms.Tensor(data["lr"][i].transpose(2,0,1)[None].astype(np.float32)/255)
            h,s=prefix(model,x,mask)
            pred=suffix(model,h,s,mask)
            if not state["rows"]:
                np.testing.assert_allclose(pred.asnumpy(),model(x,mask).asnumpy(),rtol=0,atol=1e-6)
            with np.load(target) as a:
                truth=(a["hr"]@Y)/255
                teacher=a["ensemble"]@Y
                got=pred.asnumpy()[0,:,64:-64,64:-64].transpose(1,2,0)
                np.testing.assert_allclose(got,a["zero"],rtol=0,atol=3e-6)
            scale=max(float(np.mean((got@Y-truth)**2)),1/255**2)
            tmp=location.with_suffix(".tmp")
            with tmp.open("wb") as handle:
                np.savez(handle,h=h.asnumpy(),s=s.asnumpy(),hr=truth.astype(np.float32)[None],
                         teacher=teacher.astype(np.float32)[None],scale=np.float32(scale))
            tmp.replace(location)
            state["rows"][name]=digest(location)
            dump(manifest,state)
            print("cached",i,flush=True)
        with np.load(location) as z:
            output.append(tuple(ms.Tensor(z[n]) for n in ("h","s","hr","teacher","scale")))
    return output,digest(manifest)


def parameter_groups(model):
    head=list(model.conv_before_upsample[0].get_parameters())
    last=[p for layer in model.layers[9:] for p in layer.get_parameters()]
    params={p.name:p for p in head+last}
    if len(params)!=len(head)+len(last):
        raise ValueError("Duplicate parameter names")
    return head,last,params


def apply(params,state):
    for name,p in params.items():
        p.set_data(ms.Tensor(state[name]))


def train(cache,model,cases,order,spec):
    head,last,params=parameter_groups(model)
    init={k:p.asnumpy().copy() for k,p in params.items()}
    base_record=cache/"training.json"
    rec=json.loads(base_record.read_text()) if base_record.exists() else {"spec":spec,"arms":{}}
    if rec["spec"]!=spec:
        raise ValueError("Different training protocol")
    mask=ms.Tensor(shifted_mask(64,64))
    y=ms.Tensor(Y.astype(np.float32).reshape(1,3,1,1))
    for arm in ARMS[1:]:
        checkpoint=cache/f"{arm}.npz"
        old=rec["arms"].get(arm)
        if old and checkpoint.exists() and digest(checkpoint)==old["sha256"]:
            continue
        apply(params,init)
        selected=head if arm=="head_hr" else head+last
        active={id(p) for p in selected}
        for p in model.get_parameters():
            p.requires_grad=id(p) in active
        adam=nn.Adam(selected,learning_rate=1e-5,eps=1e-8)
        use_teacher=arm=="groups_teacher"

        def objective(h,s,hr,teacher,scale):
            out=suffix(model,h,s,mask)[:,:,64:-64,64:-64]
            luma=ops.sum(out*y,dim=1)
            true=ops.mean((luma-hr).square())
            loss=(true+ops.mean((luma-teacher).square()))*.5 if use_teacher else true
            return loss/scale

        grad=ms.value_and_grad(objective,None,adam.parameters)
        losses=[]
        start=perf_counter()
        for i,j in enumerate(order):
            value,g=grad(*cases[j])
            loss=float(value.asnumpy())
            if not np.isfinite(loss):
                raise ArithmeticError((arm,i))
            adam(g)
            losses.append(loss)
            if (i+1)%8==0:
                print(arm,i+1,loss,flush=True)
        updated={p.name:p.asnumpy().copy() for p in selected}
        if not all(np.isfinite(a).all() for a in updated.values()) or not any(np.any(a!=init[n]) for n,a in updated.items()):
            raise ValueError("Invalid training endpoint")
        tmp=checkpoint.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f,**updated)
        tmp.replace(checkpoint)
        rec["arms"][arm]={"losses":losses,"sha256":digest(checkpoint),"training_seconds":perf_counter()-start,
                          "trained_parameters":sum(p.size for p in selected)}
        dump(base_record,rec)
    apply(params,init)
    return init,params,rec


def evaluate(project,cache,model,init,params,training):
    endpoints={"zero":init}
    for arm in ARMS[1:]:
        path=cache/f"{arm}.npz"
        if digest(path)!=training["arms"][arm]["sha256"]:
            raise ValueError(path)
        with np.load(path) as z:
            endpoints[arm]={**init,**dict(z)}
    records={}
    for split,ids in (("crop",CROPS),("full",FULL)):
        records[split]={}
        for k in ids:
            lr,hr=development(project,k) if split=="crop" else pair(project/"data/DIV2K",k,0)
            padded=reflect_pad_rgb(lr)
            h,w=lr.shape[:2]
            mask=ms.Tensor(shifted_mask(*padded.shape[:2]))
            x=ms.Tensor(padded.transpose(2,0,1)[None].astype(np.float32)/255)
            features,shallow=prefix(model,x,mask)
            rows={}
            for a,state in endpoints.items():
                apply(params,state)
                rgb=suffix(model,features,shallow,mask).asnumpy()[0,:,:4*h,:4*w].transpose(1,2,0)
                if not np.isfinite(rgb).all():
                    raise ArithmeticError((k,a))
                image=np.rint(255*np.clip(rgb,0,1)).astype(np.uint8)
                fp=cache/f"{split}-{k}-{a}.png"
                Image.fromarray(image).save(fp)
                regions={"full":slice(None),"center":slice(64,-64)} if split=="crop" else {"full":slice(None)}
                rows[a]={n:list(map(float,metrics(Image.fromarray(hr[s,s]),Image.fromarray(image[s,s])))) for n,s in regions.items()}
                rows[a]["sha256"]=digest(fp)
            records[split][k]=rows
            dump(cache/"predictions.json",records)
            print("scored",split,k,flush=True)
    eligible=set(ARMS[2:])
    comparisons={}
    for s,regions in (("crop",("full","center")),("full",("full",))):
        for r in regions:
            data={a:np.array([row[a][r] for row in records[s].values()]) for a in ARMS}
            diffs={}
            for a,b in [(a,"zero") for a in ARMS[1:]]+[("groups_hr","head_hr"),("groups_teacher","groups_hr")]:
                d=data[a]-data[b]
                p,q=d.mean(0)
                wins=int((d[:,0]>0).sum())
                diffs[f"{a}-{b}"]={"delta":[p,q],"wins":wins}
                if b=="zero" and (p<.01 or q<0 or wins<=len(d)//2):
                    eligible.discard(a)
            comparisons[f"{s}-{r}"]={"mean":{a:v.mean(0).tolist() for a,v in data.items()},"pairs":diffs}
    return records,comparisons,sorted(eligible)


def main(project,device):
    configure(device)
    model,_,_=load_base(project)
    cache=project/"runs/drct-last-three-finetune"
    cache.mkdir(parents=True,exist_ok=True)
    source=project/"CV_project/results/drct_rotated_phase_student.json"
    spec={"teacher":digest(source),"code":digest(Path(__file__)),"device":device,"mindspore":ms.__version__,
          "crop":CROPS,"full":FULL,"lr":1e-5}
    # JSON round-tripping uses lists for tuples.
    spec=json.loads(json.dumps(spec))
    cases,index=prefix_cache(project,cache,model,spec)
    assert len(cases)==32
    order=np.random.default_rng(120304).permutation(len(cases)).tolist()*2
    init,params,training=train(cache,model,cases,order,{**spec,"prefix":index,"batch_order":order})
    rows,summary,eligible=evaluate(project,cache,model,init,params,training)
    dump(project/"CV_project/results/drct_last_three_finetune.json",
         {"train":training,"rows":rows,"summary":summary,"eligible":eligible,
          "cost":json.loads((project/"CV_project/results/drct_directional_student.json").read_text())["cost"]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("--device",default="CPU",choices=("CPU","Ascend"))
    a=p.parse_args()
    main(a.project,a.device)
