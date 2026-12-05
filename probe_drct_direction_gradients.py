"""Measure same-source and leave-one-source-out HR gradient agreement before any update."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from train_drct_directional import ARMS, TrainingHead, head_state, training_data
from fit_drct_relation_pair import load_base
from prepare_drct_directional import configure
from select_drct_large_teacher import dump, digest


def cosine(a,b):
    return np.einsum("ij,ij->i",a,b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)).clip(1e-20)


def main(project):
    configure("CPU")
    cache=project/"runs/drct-directional-student"
    index=json.loads((cache/"features.json").read_text())
    data,masks=training_data(project,cache,index["rows"])
    model,_,_=load_base(project)
    net=TrainingHead(head_state(model),model)
    def loss(f,h,t,w,s):
        y=net(f)
        return (((1-w)*(y-h).square()+w*(y-t).square()).mean()/s).mean()
    grad=ms.value_and_grad(loss,None,net.trainable_params())
    all_grads={}
    for arm in ARMS:
        values=[]
        for i in range(len(data["hr"])):
            if arm in ("aligned","shuffled"):
                mask=data[arm][i:i+1]
            else:
                mask=np.full_like(data["aligned"][i:i+1],float(arm=="distill"))
            args=[ms.Tensor(data[key][i:i+1]) for key in ("feature","hr","teacher")]
            _,g=grad(*args,ms.Tensor(.5*mask),ms.Tensor(data["scale"][i:i+1]))
            values.append(np.concatenate([v.asnumpy().ravel() for v in g]))
        all_grads[arm]=np.array(values,dtype=np.float64)
    hr=all_grads["hr"]
    others=(hr.sum(0)-hr)/(len(hr)-1)
    summary={}
    for arm,g in all_grads.items():
        same, cross=cosine(g,hr),cosine(g,others)
        summary[arm]={"same_mean":float(same.mean()),"other_mean":float(cross.mean()),
                      "other_positive":int((cross>0).sum()),"same":same.tolist(),"other":cross.tolist()}
    dump(project/"CV_project/results/drct_directional_gradients.json",
         {"source_sha256":digest(Path(__file__)),"ids":list(masks),"initialization":"registered common zero step",
          "training_code":digest(Path(__file__).with_name("train_drct_directional.py")),"cosine":summary})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    main(p.parse_args().project)
