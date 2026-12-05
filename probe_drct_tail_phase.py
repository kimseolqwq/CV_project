"""Test averaging two final-group attention-window offsets after a shared 11-group prefix."""

import argparse
from pathlib import Path

import mindspore as ms
from mindspore import ops
import numpy as np

from drct_l import DRCTLarge, WINDOW, shifted_mask
from pilot_drct_head import DEV, crop, save_record, score
from region_pilot import digest, load_model


def shifted_final_group(model, x, offset):
    # Equal area and identical content in the center. Offsets 0 and 8 differ in grid phase.
    h, w = x.shape[1:3]
    pad = (offset, WINDOW - offset, offset, WINDOW - offset)
    padded = ops.pad(x.transpose(0, 3, 1, 2), pad, mode="reflect").transpose(0, 2, 3, 1)
    mask = ms.Tensor(shifted_mask(h + WINDOW, w + WINDOW))
    last = model.layers[-1](padded, model.indices, mask)
    return last[:, offset:offset + h, offset:offset + w]


def decode(model, shallow, x):
    body = model.conv_after_body(model.norm(x).transpose(0, 3, 1, 2)) + shallow
    return (model.conv_last(model.upsample(model.conv_before_upsample(body))) + model.mean).asnumpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "checkpoint", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("use a new output")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    model = load_model(DRCTLarge(fold_projections=True), a.checkpoint)
    record = {"device": "CPU", "checkpoint_sha256": digest(a.checkpoint), "ids": list(DEV),
              "lr_crop": 48, "scored_lr_center": 32, "mix": 0.5, "rows": {}}
    mask = ms.Tensor(shifted_mask(48, 48))
    for n in DEV:
        low, high = crop(a.data, "valid", n)
        shallow = model.conv_first(ms.Tensor(low) - model.mean)
        x = model.patch_norm(shallow.transpose(0, 2, 3, 1))
        for group in model.layers[:-1]:
            x = group(x, model.indices, mask)
        base = model.layers[-1](x, model.indices, mask)
        rows = {"base": score(high, decode(model, shallow, base))}
        for name, offset in (("aligned_pad", 0), ("half_window", WINDOW // 2)):
            other = shifted_final_group(model, x, offset)
            rows[name] = score(high, decode(model, shallow, (base + other) * 0.5))
        record["rows"][str(n)] = rows
    record["mean"] = {arm: np.mean([r[arm] for r in record["rows"].values()], axis=0).tolist()
                      for arm in ("base", "aligned_pad", "half_window")}
    save_record(a.output, record)


if __name__ == "__main__":
    main()
