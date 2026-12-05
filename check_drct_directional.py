"""Independently rescore PNGs and check the training masks against local luminance error."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(gt, pred):
    coeff = np.array([65.481,128.553,24.966])/255
    u,v = [16+(x.astype(float)@coeff)[4:-4,4:-4] for x in (gt,pred)]
    kernel = np.exp(-np.arange(-5,6)**2/(2*1.5**2))
    kernel /= kernel.sum()
    def smooth(x):
        return convolve1d(convolve1d(x,kernel,axis=0),kernel,axis=1)[5:-5,5:-5]
    mu,mv=smooth(u),smooth(v)
    varu,varv,cov=smooth(u*u)-mu**2,smooth(v*v)-mv**2,smooth(u*v)-mu*mv
    c1,c2=(.01*255)**2,(.03*255)**2
    return [float(10*np.log10(255**2/np.mean((u-v)**2))),
            float(np.mean((2*mu*mv+c1)*(2*cov+c2)/((mu**2+mv**2+c1)*(varu+varv+c2))))]


def verify_cost(project, root, record):
    from fit_drct_relation_pair import load_base
    from prepare_drct_directional import configure
    from profile_drct_depth import profile
    from train_drct_directional import install

    configure("CPU")
    model,_,_=load_base(project)
    # Count all deployed weights independently of the subset enabled for this pilot.
    for param in model.get_parameters():
        param.requires_grad=True
    measured={}
    for arm in ("zero","aligned"):
        if arm=="aligned":
            with np.load(root/"aligned-head.npz") as state:
                install(model,dict(state))
        measured[arm]=profile(12,96,model=model)
        assert measured[arm]["parameters"]==record["cost"]["parameters"]
        assert measured[arm]["total_mac"]==record["cost"]["mac"]["96"]
    assert measured["zero"]==measured["aligned"]
    return measured


def main(project):
    root=project/"runs/drct-directional-student"
    results=project/"CV_project/results"
    ref=results/"drct_directional_student.json"
    record=json.loads(ref.read_text())
    end=record["endpoints"]
    order=np.array(end["order"]).reshape(4,64)
    for epoch in order:
        np.testing.assert_array_equal(np.sort(epoch),np.arange(64))
    for arm,entry in end["arms"].items():
        assert sha(root/f"{arm}-head.npz")==entry["sha256"] and len(entry["loss"])==64
    cache_path=root/"features.json"
    assert sha(cache_path)==record["features_sha256"]
    feat=json.loads(cache_path.read_text())
    bank=project/"runs/drct-hat-l-training/train64.npz"
    assert sha(bank)==json.loads((results/"drct_hat_training_targets.json").read_text())["archive_sha256"]
    with np.load(bank) as z:
        pack=dict(z)
    coef=np.array([65.481,128.553,24.966])/255
    active=changed=beneficial=0
    direct={k:[] for k in ("all","aligned","shuffled")}
    for i,k in enumerate(pack["ids"].tolist()):
        file=root/f"train-{k}.npz"
        assert sha(file)==feat["rows"][f"train-{k}"]["sha256"]
        with np.load(file) as z:
            base=np.einsum("chw,c->hw",z["zero"].astype(float),coef)
        t=pack["teacher_y"][i]-base
        h=np.einsum("hwc,c->hw",pack["hr_center"][i].astype(float)/255,coef)-base
        grid=lambda a:a.reshape(16,8,16,8).transpose(0,2,1,3).reshape(256,64)
        dot=np.einsum("ij,ij->i",grid(t),grid(h))
        mask=dot>0
        unpack=lambda name:np.unpackbits(np.frombuffer(bytes.fromhex(end["masks"][k][name]),dtype=np.uint8)).astype(bool)
        np.testing.assert_array_equal(mask,unpack("selected"))
        shuffled=unpack("shuffled")
        assert shuffled.sum()==mask.sum()
        changed+=int((shuffled!=mask).sum())
        active+=int(mask.sum())
        beneficial+=int(((2*dot>(grid(t)**2).sum(1))&mask).sum())
        for arm,m in (("all",np.ones(256)),("aligned",mask),("shuffled",shuffled)):
            e=grid(h)-.5*m[:,None]*grid(t)
            direct[arm].append(float(10*np.log10(np.mean(h**2)/np.mean(e**2))))
    dev=project/"data/DIV2K"
    checked=0
    for k,arms in record["rows"].items():
        with Image.open(dev/f"DIV2K_valid_LR_bicubic/X4/{k}x4.png") as im:
            x,y=[16*((dim-96)//32) for dim in im.size]
        with Image.open(dev/f"DIV2K_valid_HR/{k}.png") as im:
            gt=np.array(im.crop((4*x,4*y,4*x+384,4*y+384)).convert("RGB"))
        assert hashlib.sha256(gt).hexdigest()==feat["rows"][f"valid-{k}"]["input"]["hr_sha256"]
        for arm,row in arms.items():
            file=root/f"{k}-{arm}.png"
            assert sha(file)==row["png_sha256"]
            with Image.open(file) as im:
                pred=np.array(im.convert("RGB"))
            for region,sl in (("full",slice(None)),("center",slice(64,320))):
                np.testing.assert_allclose(scores(gt[sl,sl],pred[sl,sl]),row[region],rtol=0,atol=2e-11)
                checked+=1
    assert checked==160
    output={"result_sha256":sha(ref),"area_scores_recomputed":checked,"training_blocks":64*256,
            "enabled":active,"positions_changed_by_shuffle":changed,"enabled_teacher_beats_base":beneficial,
            "training_oracle_half_step_gain_db":{k:float(np.mean(v)) for k,v in direct.items()},
            "executed_96":verify_cost(project,root,record)}
    (results/"drct_directional_student_check.json").write_text(json.dumps(output,indent=2))
    print(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    main(p.parse_args().project)
