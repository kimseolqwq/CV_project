"""Adapt the last backbone residual group; merge channel gains into the existing output matrices."""
import argparse
import fcntl
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import nn, ops
from PIL import Image

from drct_l import DRCTLarge, predict_drct_float, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from fit_drct_latent_phase import pixels
from pilot_drct_head import save_record
from probe_drct_hr_residual import LUMA
from probe_drct_normalized_y import image
from region_pilot import digest, load_model


def pack_state(model, low):
    x = ms.Tensor(np.ascontiguousarray(low.transpose(2,0,1)[None],dtype=np.float32)/255)
    mask = ms.Tensor(shifted_mask(*low.shape[:2]))
    shallow = model.conv_first(x-model.mean)
    h = model.patch_norm(shallow.transpose(0,2,3,1))
    for i,group in enumerate(model.layers):
        previous = h
        h = group(h,model.indices,mask)
    # A 12-cell margin retains the scored center plus four LR cells of real context per side.
    base = h.asnumpy()[0,12:-12,12:-12]
    branch = (h-previous).asnumpy()[0,12:-12,12:-12]
    skip = shallow.asnumpy()[0,:,12:-12,12:-12].transpose(1,2,0)
    return np.ascontiguousarray(np.concatenate((base,branch,skip),axis=-1))


def reconstruct(model, state, delta):
    base, branch, skip = ops.split(state,180,axis=-1)
    h = model.norm(base + branch * delta).transpose(0,3,1,2)
    mid = model.conv_before_upsample(model.conv_after_body(h) + skip.transpose(0,3,1,2))
    return model.upsample.interior(mid)[:,:,8:-8,8:-8] + model.mean


def fit(model, cases, schedule, width):
    delta = ms.Parameter(ms.Tensor(np.zeros(width,np.float32)),name="delta")
    opt = nn.Adam([delta],learning_rate=2e-4)
    ycoef = ms.Tensor(LUMA.reshape(1,3,1,1))

    def loss(batch, gt, scale):
        error = ops.sum((reconstruct(model,batch,delta)-gt)*ycoef,dim=1)
        return ops.mean(error**2 * scale) + 0.1*ops.mean(delta**2)

    grad = ms.value_and_grad(loss,None,opt.parameters)
    for i,y,x in schedule:
        state, gt, scale = cases[i]
        patch = ms.Tensor(state[None,y:y+16,x:x+16])
        ref = gt[y*4:(y+8)*4,x*4:(x+8)*4]
        target = ms.Tensor(ref.transpose(2,0,1)[None].astype(np.float32)/255)
        value, grads = grad(patch,target,ms.Tensor(np.float32(scale)))
        opt(grads)
        if not np.isfinite(float(value.asnumpy())):
            raise ValueError("nonfinite objective")
    return delta.asnumpy().copy()


def run(a):
    old = json.loads(a.prior.read_text())
    index_file = a.context/"predictions.json"
    idx = json.loads(index_file.read_text())
    probe = json.loads(a.probe.read_text())
    if (digest(index_file)!=old["predictions_index_sha256"] or
            digest(a.folded)!=old["folded_sha256"] or probe["folded_sha256"]!=old["folded_sha256"]
            or digest(a.kernel)!=probe["coefficients_sha256"]):
        raise ValueError("incompatible baseline")
    splits = {"train":old["train"][:64],"hold":old["hold"],"validation":old["validation"]}
    protocol = {"splits":splits,"folded_sha256":old["folded_sha256"],"kernel_sha256":probe["coefficients_sha256"],
                "crop_index_sha256":digest(index_file),"device":"CPU","mindspore":ms.__version__,
                "seed":1130,"steps":256,"lr":0.0002,"penalty":0.1,"training_lr_center":8,
                "gate":{"mean_psnr_gain":0.01,"strict_majority":True,"min_ssim_gain":0,
                        "channel_must_beat_shared_mean_psnr":True}}
    spec = a.cache/"protocol.json"
    if spec.exists() and json.loads(spec.read_text())!=protocol:
        raise ValueError("different cache protocol")
    save_record(spec,protocol)
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target="CPU",runtime_num_threads=3)
    model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True),a.folded),a.kernel)
    journal = a.cache/"states.json"
    states = json.loads(journal.read_text()) if journal.exists() else {}
    cases = {}
    for ids in splits.values():
        for i in ids:
            k = f"{i:04d}"
            crop = idx[k]["crop"]
            lr,hr = [pixels(a.data,k,arm,crop) for arm in ("lr","hr")]
            path = a.cache/f"{k}.npy"
            if not path.exists() or states.get(k)!=digest(path):
                array = pack_state(model,lr)
                if not np.all(np.isfinite(array)):
                    raise ValueError(k)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.save(f,array)
                tmp.replace(path)
                states[k]=digest(path)
                save_record(journal,states)
                if len(states)%16==0:
                    print("cached",len(states),flush=True)
            gt = hr[64:-64,64:-64]
            base_path = a.context/f"{k}.npy"
            if digest(base_path)!=idx[k]["prediction_sha256"]:
                raise ValueError(base_path)
            base = np.load(base_path,mmap_mode="r")[:,64:-64,64:-64].transpose(1,2,0)
            error = (base - gt.astype(np.float32)/255)@LUMA
            scale = 1/max(np.mean(error**2),1/255**2)
            cases[i] = (np.load(path,mmap_mode="r"),gt,scale)
    rng = np.random.default_rng(1130)
    schedule = [(i,*rng.integers(0,25,2)) for epoch in range(4) for i in rng.permutation(splits["train"])]
    gains = {"zero":np.zeros(1,np.float32)}
    for name,width in (("shared",1),("channel",180)):
        gains[name] = fit(model,cases,schedule,width)
    rec = {**protocol,"state_index_sha256":digest(journal),"gain_offsets":{k:v.tolist() for k,v in gains.items()},
           "rows":{}}
    for split,ids in splits.items():
        rec["rows"][split] = {}
        for i in ids:
            state,gt,_ = cases[i]
            ref = Image.fromarray(gt)
            row = {}
            for name,values in gains.items():
                sr = reconstruct(model,ms.Tensor(np.asarray(state)[None]),ms.Tensor(values)).asnumpy()[0]
                row[name] = list(map(float,metrics(ref,image(sr))))
            rec["rows"][split][f"{i:04d}"]=row
    # Fold the learned gains into the two linear paths at the last group's output.
    block = model.layers[11].blocks[4]
    factor = 1+gains["channel"]
    for param in (block.skip_projection.weight,block.fc2.weight):
        param.set_data(ms.Tensor(param.asnumpy()*factor[:,None]))
    block.fc2.bias.set_data(ms.Tensor(block.fc2.bias.asnumpy()*factor))
    rec["merged_checks"] = {}
    for i in (splits["train"][0],splits["hold"][0],splits["validation"][0]):
        k=f"{i:04d}"
        state,gt,_=cases[i]
        explicit=reconstruct(model,ms.Tensor(np.asarray(state)[None]),ms.Tensor(gains["channel"])).asnumpy()[0]
        merged=predict_drct_float(model,pixels(a.data,k,"lr",idx[k]["crop"]))[64:-64,64:-64].transpose(2,0,1)
        gap=float(np.max(abs(merged-explicit)))
        if gap>1e-5:
            raise ValueError(f"merged checkpoint mismatch {k}: {gap}")
        rec["merged_checks"][k]={"float_peak":gap,"deployed":list(map(float,metrics(Image.fromarray(gt),image(merged))))}
    save_record(a.output,rec)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","context","prior","folded","kernel","probe","cache","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    with (a.cache/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.output.exists():
            p.error("result exists")
        run(a)


if __name__=="__main__":
    main()
