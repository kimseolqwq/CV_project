"""Evaluate one DRCT checkpoint in a fresh process on named, complete DIV2K validation images."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DEFAULT_MLP_WIDTHS, DRCTLarge, predict_drct
from evaluate_set14 import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--mlp-widths", type=int, nargs=5, default=DEFAULT_MLP_WIDTHS)
    parser.add_argument("--ids", type=int, nargs="+", default=[830, 854])
    parser.add_argument("--device", choices=["CPU", "Ascend"], required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--group4-adapter", action="store_true", help="load an exported 11-group model with its residual adapter")
    parser.add_argument("--fold-projections", action="store_true", help="load a checkpoint exported with fold_drct_projections.py")
    parser.add_argument("--polyphase",type=Path,help="use the frozen low-resolution reconstruction kernel")
    parser.add_argument("--polyphase-probe",type=Path,help="record identifying the kernel and its backbone")
    args = parser.parse_args()
    if args.fold_projections and args.group4_adapter:
        parser.error("the group-four adapter uses its own network definition")
    if bool(args.polyphase)!=bool(args.polyphase_probe) or (args.polyphase and (not args.fold_projections or args.groups!=12)):
        parser.error("polyphase requires the 12-group folded model and its kernel record")
    if args.group4_adapter and (args.groups != 11 or tuple(args.mlp_widths) != DEFAULT_MLP_WIDTHS):
        parser.error("the group-four adapter uses 11 groups and standard MLP widths")
    if args.output.exists() or args.warmup < 0 or args.passes < 1:
        parser.error("use a new output and a positive pass count")
    if not set(args.ids) <= set(range(801, 901)) or len(set(args.ids)) != len(args.ids):
        parser.error("specify distinct DIV2K validation IDs")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    if args.group4_adapter:
        from drct_group_adapter import DRCTGroupAdapter
        model = DRCTGroupAdapter()
    else:
        model = DRCTLarge(groups=args.groups, mlp_widths=args.mlp_widths, fold_projections=args.fold_projections)
    missing, extra = ms.load_param_into_net(
        model, ms.load_checkpoint(str(args.checkpoint)), strict_load=True
    )
    if missing or extra:
        raise ValueError(f"checkpoint mismatch: {missing}, {extra}")
    model.set_train(False)
    with args.checkpoint.open("rb") as f:
        weight_hash = hashlib.file_digest(f, "sha256").hexdigest()
    if args.polyphase:
        from drct_polyphase_tail import install_polyphase_tail
        from region_pilot import digest
        probe = json.loads(args.polyphase_probe.read_text())
        if probe["folded_sha256"]!=weight_hash or digest(args.polyphase)!=probe["coefficients_sha256"]:
            raise ValueError("polyphase kernel or backbone mismatch")
        model = install_polyphase_tail(model,args.polyphase)
    record = {
        "device": args.device,
        "mindspore": ms.__version__,
        "groups": args.groups,
        "group4_adapter": args.group4_adapter,
        "fold_projections": args.fold_projections,
        "mlp_widths": args.mlp_widths,
        "parameters": sum(p.size for p in model.trainable_params()),
        "checkpoint_sha256": weight_hash,
        "warmup_per_image": args.warmup,
        "timed_passes": args.passes,
        "timed_scope": "in-memory whole RGB input to quantized RGB host output, batch 1, FP32, PYNATIVE",
        "images": {},
    }
    if args.polyphase:
        record["coefficients_sha256"] = probe["coefficients_sha256"]
    for n in args.ids:
        key = f"{n:04d}"
        with Image.open(args.data / "DIV2K_valid_LR_bicubic" / "X4" / f"{key}x4.png") as im:
            low = np.array(im.convert("RGB"))
        with Image.open(args.data / "DIV2K_valid_HR" / f"{key}.png") as im:
            high = im.crop((0, 0, low.shape[1] * 4, low.shape[0] * 4)).convert("RGB")
        for _ in range(args.warmup):
            predict_drct(model, low)
        if args.device == "Ascend":
            ms.runtime.synchronize()
            ms.runtime.reset_peak_memory_stats()
        times = []
        for _ in range(args.passes):
            start = perf_counter()
            image = predict_drct(model, low)
            if args.device == "Ascend":
                ms.runtime.synchronize()
            times.append((perf_counter() - start) * 1000)
        psnr, ssim = metrics(high, image)
        row = {
            "lr_hw": list(low.shape[:2]),
            "psnr": psnr,
            "ssim": ssim,
            "elapsed_ms": times,
            "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        }
        if args.device == "Ascend":
            row["peak_allocated_bytes"] = int(ms.runtime.max_memory_allocated())
            row["peak_reserved_bytes"] = int(ms.runtime.max_memory_reserved())
        record["images"][key] = row
        print(key, psnr, ssim, flush=True)
    record["mean_quality"] = np.mean(
        [[v["psnr"], v["ssim"]] for v in record["images"].values()], axis=0
    ).tolist()
    with args.output.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
