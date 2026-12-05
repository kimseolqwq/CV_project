"""Cross-framework probes for the fixed DRCT-L port. Run 'reference' then 'compare'."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def reference(args):
    import torch
    # BasicSR 1.4.2 imports this historical name when loading its degradation utilities.
    from torchvision.transforms import functional
    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
    from convert_drct_l import SOURCE_SHA256

    with args.weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Reference requires the released DRCT-L checkpoint")
    spec = importlib.util.spec_from_file_location("official_drct", args.architecture)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.set_num_threads(2)
    model = module.DRCT(upscale=4, in_chans=3, img_size=64, window_size=16, gc=32,
                        img_range=1., depths=[6]*12, embed_dim=180, num_heads=[6]*12,
                        mlp_ratio=2, upsampler="pixelshuffle", resi_connection="1conv")
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True)["params_ema"], strict=True)
    model.eval()
    rng = np.random.default_rng(13)
    arrays = {}
    with torch.inference_mode():
        for h, w in ((32, 48), (64, 64)):
            x = rng.random((1, 3, h, w), dtype=np.float32)
            arrays[f"x_{h}_{w}"] = x
            arrays[f"y_{h}_{w}"] = model(torch.from_numpy(x)).numpy()
    with args.output.open("xb") as file:
        np.savez(file, **arrays)


def compare(args):
    import mindspore as ms
    from drct_l import DRCTLarge, shifted_mask

    model = DRCTLarge()
    missing, extra = ms.load_param_into_net(model, ms.load_checkpoint(str(args.weights)), strict_load=True)
    if missing or extra:
        raise ValueError(f"Checkpoint mismatch: {missing}, {extra}")
    model.set_train(False)
    rows = []
    with np.load(args.probes, allow_pickle=False) as probes:
        for h, w in ((32, 48), (64, 64)):
            actual = model(ms.Tensor(probes[f"x_{h}_{w}"]), ms.Tensor(shifted_mask(h, w))).asnumpy()
            expected = probes[f"y_{h}_{w}"]
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                raise ValueError(f"Invalid output on {h}x{w}")
            delta = np.abs(actual - expected)
            row = {"lr_size": [h, w], "mean_abs": float(delta.mean()), "max_abs": float(delta.max())}
            print(row, flush=True)
            if not (row["max_abs"] < 0.5 / 255 and row["mean_abs"] < 0.01 / 255):
                raise ValueError("Difference exceeds the pre-quantization tolerance")
            rows.append(row)
    with args.output.open("x") as file:
        json.dump(rows, file, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    ref = sub.add_parser("reference")
    ref.add_argument("architecture", type=Path, help="official drct/archs/DRCT_arch.py")
    ref.add_argument("weights", type=Path)
    ref.add_argument("output", type=Path, help="new .npz file")
    ms = sub.add_parser("compare")
    ms.add_argument("weights", type=Path)
    ms.add_argument("probes", type=Path)
    ms.add_argument("output", type=Path, help="new .json file")
    args = parser.parse_args()
    if args.action == "reference":
        reference(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
