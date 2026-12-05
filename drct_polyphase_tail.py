"""Use a low-resolution linear reconstruction kernel and preserve DRCT's finite-image boundaries."""
import argparse
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct, predict_drct_float
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from profile_drct_depth import profile
from region_pilot import digest, load_model
from train_div2k import load_pair


class PolyphaseTail(nn.Cell):
    def __init__(self, upsample, last, weight, bias):
        super().__init__()
        self.original = nn.SequentialCell(upsample, last)
        self.interior = nn.SequentialCell(
            nn.Conv2d(64, 48, 5, pad_mode="valid", has_bias=True,
                      weight_init=ms.Tensor(weight), bias_init=ms.Tensor(bias)),
            nn.PixelShuffle(4),
        )

    def construct(self, features):
        h, w = features.shape[-2:]
        if h <= 4 or w <= 4 or 8*(h+w)*764928 + (h-4)*(w-4)*76800 >= h*w*764928:
            return self.original(features)
        top = self.original(features[:, :, :4, :])[:, :, :8, :]
        bottom = self.original(features[:, :, -4:, :])[:, :, -8:, :]
        left = self.original(features[:, :, :, :4])[:, :, 8:-8, :8]
        right = self.original(features[:, :, :, -4:])[:, :, 8:-8, -8:]
        middle = ops.concat((left, self.interior(features), right), axis=3)
        return ops.concat((top, middle, bottom), axis=2)


def install_polyphase_tail(model, coefficients):
    with np.load(coefficients) as data:
        tail = PolyphaseTail(model.upsample, model.conv_last, data["weight"], data["bias"])
    model.upsample = tail
    model.conv_last = nn.Identity()
    model.set_train(False)
    return model


def score_set14(a, candidate, probe):
    reference = json.loads(a.set14_reference.read_text())
    if reference["folded_sha256"] != probe["folded_sha256"]:
        raise ValueError("Set14 reference has different folded weights")
    meta = {"device":"CPU", "mindspore":ms.__version__, "dataset":"Set14 x4, full images",
            "folded_sha256":probe["folded_sha256"], "coefficients_sha256":probe["coefficients_sha256"],
            "reference_sha256":digest(a.set14_reference)}
    record = json.loads(a.output.read_text()) if a.output.exists() else {**meta,"rows":{}}
    if any(record.get(k) != v for k,v in meta.items()):
        raise ValueError("incompatible Set14 result")
    a.save_pngs.mkdir(parents=True,exist_ok=True)
    for i in range(1,15):
        key = f"img_{i:03d}"
        stem = key + "_SRF_4"
        dest = a.save_pngs / f"{stem}_SR.png"
        low, high = load_pair(a.data/f"{stem}_LR.png",a.data/f"{stem}_HR.png")
        gt = Image.fromarray(high)
        with Image.open(a.folded_pngs/dest.name) as im:
            base = im.convert("RGB")
        base_scores = list(map(float,metrics(gt,base)))
        np.testing.assert_allclose(base_scores,reference["rows"][key]["folded"],atol=1e-12,rtol=0)
        row = record["rows"].get(key,{})
        if dest.exists() and row.get("output_sha256")==digest(dest):
            with Image.open(dest) as im:
                output = im.convert("RGB")
        else:
            output = predict_drct(candidate,low)
            tmp = dest.with_suffix(".tmp")
            output.save(tmp,format="PNG")
            tmp.replace(dest)
        diff = np.abs(np.asarray(base,dtype=np.int16)-np.asarray(output,dtype=np.int16))
        record["rows"][key] = {"base":base_scores,"candidate":list(map(float,metrics(gt,output))),
                               "output_sha256":digest(dest),"channels":int(diff.size),
                               "changed":int(np.count_nonzero(diff)),"max_uint8_error":int(diff.max())}
        save_record(a.output,record)
    record["mean"] = {arm:np.mean([row[arm] for row in record["rows"].values()],axis=0).tolist()
                      for arm in ("base","candidate")}
    save_record(a.output,record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","checkpoint","coefficients","probe","output"):
        p.add_argument(key,type=Path)
    for key in ("set14-reference","folded-pngs","save-pngs"):
        p.add_argument(f"--{key}",type=Path)
    a = p.parse_args()
    set14_args = [a.set14_reference,a.folded_pngs,a.save_pngs]
    if any(set14_args) and not all(set14_args):
        p.error("Set14 evaluation requires the reference, folded PNGs and output PNG directory")
    if a.output.exists() and not a.set14_reference:
        p.error("choose a new output")
    probe = json.loads(a.probe.read_text())
    if digest(a.coefficients) != probe["coefficients_sha256"] or digest(a.checkpoint) != probe["folded_sha256"]:
        raise ValueError("kernel or backbone checksum mismatch")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=1)
    candidate = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), a.checkpoint), a.coefficients)
    if a.set14_reference:
        score_set14(a,candidate,probe)
        return
    original = load_model(DRCTLarge(fold_projections=True), a.checkpoint)
    rows = []
    for i,h,w in ((810,13,15),(846,62,93),(898,79,111)):
        key = f"{i:04d}"
        lr, hr = load_pair(a.data/"DIV2K_valid_LR_bicubic/X4"/f"{key}x4.png",
                           a.data/"DIV2K_valid_HR"/f"{key}.png")
        y,x = (lr.shape[0]-h)//2,(lr.shape[1]-w)//2
        pixels = lr[y:y+h,x:x+w]
        gt = Image.fromarray(hr[4*y:4*(y+h),4*x:4*(x+w)])
        src, dst = [predict_drct_float(model, pixels) for model in (original,candidate)]
        q, p8 = [np.rint(np.clip(rgb,0,1)*255).astype(np.uint8) for rgb in (src,dst)]
        diff = np.abs(p8.astype(np.int16)-q)
        peak = float(np.abs(src-dst).max())
        if peak > 1e-5 or diff.max() > 1:
            raise ValueError(f"{key} parity error {peak}, {diff.max()}")
        rows.append({"id":key,"lr_hw":[h,w],"float_peak":peak,
                     "changed":int(np.count_nonzero(diff)),"channels":int(diff.size),
                     "max_uint8_error":int(diff.max()),"base":list(map(float,metrics(gt,Image.fromarray(q)))),
                     "candidate":list(map(float,metrics(gt,Image.fromarray(p8))))})
    data = {"device":"CPU","mindspore":ms.__version__,"checkpoint_sha256":digest(a.checkpoint),
            "coefficients_sha256":digest(a.coefficients),"rows":rows,"profile_64":profile(12,64,model=candidate),
            "parameters":{n:sum(p.size for p in model.trainable_params())
                          for n,model in (("folded",original),("polyphase",candidate))}}
    save_record(a.output,data)


if __name__=="__main__":
    main()
