"""Time complete single-crop host-to-host SR including selection, context, transfer and stitching."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct
from evaluate_set14 import luminance
from region_pilot import REGIONS, VALID, center, crop, descriptors, digest, load_model, refine
from rlfn_ntire import RLFNNTIRE, predict_rlfn
from score_region_pilot import choose
from sr_model import CompactSR
from train_div2k import pairs, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=["compact", "dense_drct", "rlfn", "learned", "edge"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    for flag in ("compact", "drct", "rlfn", "pilot-result"):
        parser.add_argument("--"+flag, type=Path)
    parser.add_argument("--fast-model", choices=["compact", "rlfn"], help="fast model for edge routing; learned uses the saved choice")
    parser.add_argument("--device", choices=["Ascend", "CPU"], required=True)
    parser.add_argument("--drct-groups", type=int, default=12,
                        help="depth of the checkpoint used for standalone dense DRCT inference")
    parser.add_argument("--pre-cropped", action="store_true", help="read the fixed 64x64 RGB PNGs directly from the data directory")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--passes", type=int, default=3, help="timed passes over the 16 fixed inputs")
    parser.add_argument("--smoke", action="store_true", help="check one crop with one warm-up and one timed pass")
    args = parser.parse_args()
    if not 1 <= args.drct_groups <= 12 or (args.drct_groups != 12 and args.policy != "dense_drct"):
        parser.error("student checkpoints require dense_drct and 1 to 12 groups")
    if min(args.warmup, args.passes) < 1 or args.output.exists():
        parser.error("Use positive counts and a new output")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    adaptive = args.policy in ("learned", "edge")
    result = None
    fast_key = args.fast_model or "compact"
    if args.policy == "learned":
        if args.pilot_result is None:
            parser.error("--pilot-result is required for the learned policy")
        result = json.loads(args.pilot_result.read_text())
        fast_key = result["config"].get("fast_model", "compact")
        if fast_key not in ("compact", "rlfn") or (args.fast_model and args.fast_model != fast_key):
            parser.error("Requested fast model does not match the trained selector")
    elif args.fast_model and not adaptive:
        parser.error("--fast-model applies only to adaptive routing")
    models, hashes = {}, {}
    for needed, name, cls in [((adaptive and fast_key == "compact") or args.policy == "compact", "compact", CompactSR),
                              (adaptive or args.policy == "dense_drct", "drct", DRCTLarge),
                              ((adaptive and fast_key == "rlfn") or args.policy == "rlfn", "rlfn", RLFNNTIRE)]:
        if needed:
            path = getattr(args, name)
            if path is None:
                parser.error(f"--{name} is required for {args.policy}")
            network = cls(groups=args.drct_groups) if name == "drct" else cls()
            models[name] = load_model(network, path)
            hashes[name] = digest(path)
    selector = None
    if result is not None:
        if any(result["config"][k+"_sha256"] != h for k, h in hashes.items()):
            parser.error("The selector was trained with different checkpoints")
        selector = result["selector"]
    ids = list(VALID)[:1] if args.smoke else list(VALID)
    if args.pre_cropped:
        inputs = {}
        for idx in ids:
            with Image.open(args.data/f"{idx:04}.png") as im:
                if im.mode != "RGB" or im.size != (64, 64):
                    raise ValueError(f"Invalid fixed crop for {idx}")
                inputs[idx] = im.copy()
    else:
        files = {int(hr.stem): (lr, hr) for lr, hr in pairs(args.data, "valid")}
        inputs = {i: center(*files[i])[0] for i in ids}
    warmup, passes = (1, 1) if args.smoke else (args.warmup, args.passes)

    def run(lr):
        low = np.asarray(lr)
        if args.policy == "dense_drct":
            return predict_drct(models["drct"], low), None
        if args.policy == "rlfn":
            return predict_rlfn(models["rlfn"], low), None
        fast = predict_rlfn(models["rlfn"], low) if fast_key == "rlfn" else predict(models["compact"], low)
        if not adaptive:
            return fast, None
        if args.policy == "edge":
            gy, gx = np.gradient(luminance(lr))
            edge = np.abs(gy)+np.abs(gx)
            region = max(REGIONS, key=lambda k: crop(edge, REGIONS[k][0]).mean())
        else:
            region = choose(descriptors(lr, fast), selector)
        return refine(models["drct"], low, fast, region), region

    for n in range(warmup):
        run(inputs[ids[n % len(ids)]])
    memory = None
    if args.device == "Ascend":
        ms.runtime.synchronize()
        memory = {"allocated_after_warmup_bytes": int(ms.runtime.memory_allocated()),
                  "reserved_after_warmup_bytes": int(ms.runtime.memory_reserved()),
                  "peak_allocated_through_warmup_bytes": int(ms.runtime.max_memory_allocated()),
                  "peak_reserved_through_warmup_bytes": int(ms.runtime.max_memory_reserved())}
        ms.runtime.reset_peak_memory_stats()
    rng = np.random.default_rng(13)
    records = []
    samples = {}
    for _ in range(passes):
        for idx in rng.permutation(ids):
            if args.device == "Ascend":
                ms.runtime.synchronize()
            start = perf_counter_ns()
            image, region = run(inputs[idx])
            if args.device == "Ascend":
                ms.runtime.synchronize()
            elapsed = (perf_counter_ns()-start) / 1e6
            if image.size != (256, 256):
                raise RuntimeError("Unexpected output shape")
            samples[str(idx)] = hashlib.sha256(image.tobytes()).hexdigest()
            records.append({"image": int(idx), "region": region, "elapsed_ms": elapsed})
    if memory is not None:
        memory["timed_peak_allocated_bytes"] = int(ms.runtime.max_memory_allocated())
        memory["timed_peak_reserved_bytes"] = int(ms.runtime.max_memory_reserved())
    times = [r["elapsed_ms"] for r in records]
    record = {"policy": args.policy, "fast_model": fast_key if adaptive else None, "device": args.device, "mindspore": ms.__version__, "mode": "PYNATIVE",
              "scope": "in-memory LR RGB image through host RGB output; excludes file I/O and model load",
              "mindspore_device_memory_pool": memory, "smoke": args.smoke, "warmup": warmup, "passes": passes, "weights": hashes,
              "selector_file_sha256": digest(args.pilot_result) if selector else None,
              "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
              "lr_rgb_sha256": {str(i): hashlib.sha256(im.tobytes()).hexdigest() for i, im in inputs.items()},
              "output_rgb_sha256": samples, "measurements": records}
    if args.policy == "dense_drct":
        record["drct_groups"] = args.drct_groups
        record["parameters"] = sum(p.size for p in models["drct"].trainable_params())
    with args.output.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
