"""Reconstruct all fourteen Set14 x4 images from a trained baseline or fusion checkpoint."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mindspore as ms
import numpy as np
from PIL import Image

from sr_model import MODELS
from train_div2k import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="new directory for the fourteen SR PNGs")
    parser.add_argument("--device", choices=["CPU", "Ascend"], default="CPU")
    parser.add_argument("--model", choices=[*MODELS, "drct-l", "drct-group4-adapter", "rlfn-ntire"], default="baseline")
    parser.add_argument("--drct-groups", type=int, choices=range(1, 13), help="group count of the exported DRCT checkpoint")
    parser.add_argument("--drct-mlp-widths", type=int, nargs=5, help="hidden widths of the five blocks in each DRCT group")
    parser.add_argument("--fold-projections", action="store_true", help="use the exported DRCT projection fold")
    args = parser.parse_args()
    if args.fold_projections and args.model != "drct-l":
        parser.error("--fold-projections requires --model drct-l")
    if args.drct_mlp_widths is not None and args.model != "drct-l":
        parser.error("--drct-mlp-widths requires --model drct-l")
    if args.drct_groups is not None and args.model != "drct-l":
        parser.error("--drct-groups requires --model drct-l")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.model == "drct-l":
        from drct_l import DEFAULT_MLP_WIDTHS, DRCTLarge, predict_drct
        model = DRCTLarge(groups=args.drct_groups or 12, mlp_widths=args.drct_mlp_widths or DEFAULT_MLP_WIDTHS,
                          fold_projections=args.fold_projections)
        reconstruct = predict_drct
    elif args.model == "drct-group4-adapter":
        from drct_l import predict_drct
        from drct_group_adapter import DRCTGroupAdapter
        model, reconstruct = DRCTGroupAdapter(), predict_drct
    elif args.model == "rlfn-ntire":
        from rlfn_ntire import RLFNNTIRE, predict_rlfn
        model, reconstruct = RLFNNTIRE(), predict_rlfn
    else:
        model, reconstruct = MODELS[args.model](), predict
    missing, unused = ms.load_param_into_net(model, ms.load_checkpoint(str(args.checkpoint)), strict_load=True)
    if missing or unused:
        raise ValueError(f"Checkpoint mismatch: {missing}, {unused}")
    model.set_train(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        for number in range(1, 15):
            stem = f"img_{number:03}_SRF_4"
            with Image.open(args.pairs / f"{stem}_LR.png") as image:
                result = reconstruct(model, np.asarray(image.convert("RGB")))
            result.save(Path(directory) / f"{stem}_SR.png")
            print(f"Reconstructed {number}/14", flush=True)
        Path(directory).rename(args.output)


if __name__ == "__main__":
    main()
