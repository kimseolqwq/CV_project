"""Measure the share of luminance MSE due to the mean error on each DIV2K center crop."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from evaluate_set14 import luminance
from score_div2k_centers import center_pair, HALO, SIDE
from sr_model import CompactSR
from train_div2k import batch_tensor, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new output")
    files = pairs(args.data, "valid")
    model = CompactSR()
    model.set_train(False)
    result = []
    for path in args.checkpoints:
        missing, extra = ms.load_param_into_net(model, ms.load_checkpoint(str(path)), strict_load=True)
        if missing or extra:
            raise ValueError(f"Checkpoint mismatch: {missing}, {extra}")
        records = []
        for low, high in files:
            lr, ref = center_pair(low, high)
            raw = model(batch_tensor([lr])).asnumpy()[0].transpose(1, 2, 0)
            a, b = 4 * HALO, 4 * (HALO + SIDE)
            sr = Image.fromarray(np.rint(255 * np.clip(raw[a:b, a:b], 0, 1)).astype(np.uint8))
            error = (luminance(sr) - luminance(ref))[4:-4, 4:-4]
            bias = float(error.mean())
            mse = float(np.square(error).mean())
            centered_mse = float(np.square(error - bias).mean())
            if not np.isclose(mse, bias**2 + centered_mse, atol=1e-10):
                raise ValueError(f"MSE decomposition failed on {high.stem}")
            records.append({"image": high.stem, "mean_error_y": bias, "mse_y": mse,
                            "centered_mse_y": centered_mse})
        signed = np.array([r["mean_error_y"] for r in records])
        mse = np.array([r["mse_y"] for r in records])
        summary = {"mean_signed_error_y": float(signed.mean()),
                   "median_absolute_mean_error_y": float(np.median(np.abs(signed))),
                   "fraction_of_total_mse_from_patch_means": float(np.sum(signed**2) / mse.sum()),
                   "mean_psnr_y": float(np.mean(10 * np.log10(255**2 / mse)))}
        result.append({"checkpoint": path.name, "summary": summary, "images": records})
        print(path.name, summary, flush=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
