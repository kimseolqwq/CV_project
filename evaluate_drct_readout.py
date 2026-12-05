"""Compare fitted DRCT-L readouts on whole images and export ordinary DRCT-L checkpoints."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, reflect_pad_rgb, shifted_mask
from evaluate_set14 import metrics
from fit_drct_readout import pre_readout
from pilot_drct_head import save_record
from region_pilot import digest, load_model


def set_head(net, weights):
    net.conv_last.weight.set_data(ms.Tensor(weights["weight"]))
    net.conv_last.bias.set_data(ms.Tensor(weights["bias"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("fit", type=Path)
    p.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    cmd = p.add_subparsers(dest="task", required=True)
    export = cmd.add_parser("export")
    export.add_argument("arm", choices=("hr", "four"))
    export.add_argument("output", type=Path)
    score = cmd.add_parser("score")
    score.add_argument("data", type=Path)
    score.add_argument("output", type=Path)
    score.add_argument("--ids", type=int, nargs="+", required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a new output file")
    if json.loads((a.fit / "fit.json").read_text())["teacher_sha256"] != digest(a.checkpoint):
        p.error("teacher and readout do not match")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    if a.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    model = load_model(DRCTLarge(), a.checkpoint)
    if a.task == "export":
        with np.load(a.fit / f"{a.arm}.npz") as weights:
            set_head(model, weights)
        ms.save_checkpoint(model, str(a.output))
        return
    if len(set(a.ids)) != len(a.ids) or not set(a.ids) <= set(range(801, 901)):
        p.error("specify distinct DIV2K validation IDs")
    weights = {"baseline": {"weight": model.conv_last.weight.asnumpy().copy(),
                            "bias": model.conv_last.bias.asnumpy().copy()}}
    for arm in ("four", "hr"):
        with np.load(a.fit / f"{arm}.npz") as archive:
            weights[arm] = dict(archive)
    record = {"device": a.device, "mindspore": ms.__version__, "rows": {}}
    for n in a.ids:
        key = f"{n:04d}"
        with Image.open(a.data / "DIV2K_valid_LR_bicubic/X4" / f"{key}x4.png") as im:
            low = np.asarray(im.convert("RGB"))
        h, w = low.shape[:2]
        with Image.open(a.data / "DIV2K_valid_HR" / f"{key}.png") as im:
            high = im.crop((0, 0, w * 4, h * 4)).convert("RGB")
        pad = reflect_pad_rgb(low)
        features = pre_readout(model, np.ascontiguousarray(pad.transpose(2, 0, 1)[None], dtype=np.float32) / 255.,
                               ms.Tensor(shifted_mask(*pad.shape[:2])))
        rows = {}
        for arm, head in weights.items():
            set_head(model, head)
            rgb = (model.conv_last(features) + model.mean).asnumpy()[0, :, :4*h, :4*w].transpose(1, 2, 0)
            if not np.isfinite(rgb).all():
                raise ValueError(f"nonfinite image in {arm}/{key}")
            image = Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))
            rows[arm] = list(map(float, metrics(high, image)))
        record["rows"][key] = rows
        save_record(a.output, record)
        print(key, rows, flush=True)


if __name__ == "__main__":
    main()
