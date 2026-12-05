"""Prepare two equal-size DIV2K HR-only training arms with differing source coverage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from select_drct_large_teacher import digest, dump


def main(project):
    results=project/"CV_project/results"
    prior=json.loads((results/"drct_hat_training_targets.json").read_text())
    eligible=sorted(set(range(1,801))-{int(k) for k in prior["ids"]})
    rng=np.random.default_rng(120221)
    ids=rng.choice(eligible,256,replace=False)
    cache=project/"runs/drct-coverage-pair"
    cache.mkdir(parents=True,exist_ok=True)
    path=cache/"pairs448.npz"
    manifest=results/"drct_coverage_pair_plan.json"
    if manifest.exists():
        previous=json.loads(manifest.read_text())
        if previous["builder_sha256"]!=digest(Path(__file__)) or previous["bank_sha256"]!=digest(path):
            raise ValueError("Changed crop bank or protocol")
        return
    data=project/"data/DIV2K"
    lrs,hrs,rows=[],[],[]
    few,many=[],[]
    for pos,n in enumerate(ids):
        k=f"{n:04d}"
        with Image.open(data/f"DIV2K_train_LR_bicubic/X4/{k}x4.png") as low, Image.open(data/f"DIV2K_train_HR/{k}.png") as high:
            w,h=low.size
            if min(w//2,h//2)<64 or high.width<4*w or high.height<4*h:
                raise ValueError(k)
            quads=rng.permutation(4)
            for j,q in enumerate(quads if pos<64 else quads[:1]):
                left,right=(0,w//2) if q%2==0 else (w//2,w)
                top,bottom=(0,h//2) if q<2 else (h//2,h)
                x,y=int(rng.integers(left,right-64+1)),int(rng.integers(top,bottom-64+1))
                lr=np.array(low.crop((x,y,x+64,y+64)).convert("RGB"))
                hr=np.array(high.crop((4*x+64,4*y+64,4*x+192,4*y+192)).convert("RGB"))
                idx=len(rows)
                if pos<64:
                    few.append(idx)
                if j==0:
                    many.append(idx)
                rows.append({"source":k,"lr_xy":[x,y],"lr_sha256":hashlib.sha256(lr).hexdigest(),
                             "hr_center_sha256":hashlib.sha256(hr).hexdigest()})
                lrs.append(lr)
                hrs.append(hr)
    if len(rows)!=448 or len(few)!=256 or len(many)!=256 or len(set(few)&set(many))!=64:
        raise ValueError("Invalid source balance")
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,lr=np.stack(lrs),hr_center=np.stack(hrs),few=np.array(few),many=np.array(many))
    tmp.replace(path)
    dump(manifest,{"seed":120221,"builder_sha256":digest(Path(__file__)),"bank_sha256":digest(path),
                   "excluded_prior_sources":prior["ids"],"few_64x4":few,"many_256x1":many,"rows":rows})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    main(p.parse_args().project)
