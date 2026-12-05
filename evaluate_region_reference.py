"""Score the published lightweight RLFN on the region pilot's identical validation crops."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from region_pilot import VALID, center, digest, load_model, measure
from rlfn_ntire import RLFNNTIRE, predict_rlfn
from train_div2k import pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "checkpoint", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    model = load_model(RLFNNTIRE(), args.checkpoint)
    files = {int(hr.stem): (lr, hr) for lr, hr in pairs(args.data, "valid")}
    rows = []
    for i in VALID:
        low, high = files[i]
        lr, hr = center(low, high)
        sr = predict_rlfn(model, np.asarray(lr))
        rows.append({"image": i, "lr_sha256": digest(low), "hr_sha256": digest(high), **measure(hr, sr)})
    result = {"model": "rlfn-ntire", "checkpoint_sha256": digest(args.checkpoint), "rows": rows,
              "mean": {k: float(np.mean([r[k] for r in rows])) for k in ["psnr_y", "ssim_y"]}}
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["mean"])


if __name__ == "__main__":
    main()
