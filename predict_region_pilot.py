"""Apply the frozen development selector on one 64x64 RGB LR crop, without HR."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge
from region_pilot import descriptors, digest, load_model, refine
from score_region_pilot import choose
from rlfn_ntire import RLFNNTIRE, predict_rlfn
from sr_model import CompactSR
from train_div2k import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "fast", "drct", "pilot_result", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=["CPU", "Ascend"], default="CPU")
    args = parser.parse_args()
    result = json.loads(args.pilot_result.read_text())
    fast_key = result["config"].get("fast_model", "compact")
    if fast_key not in ("compact", "rlfn"):
        parser.error("Unknown fast model")
    if any(digest(path) != result["config"][key] for path, key in
           [(args.fast, fast_key+"_sha256"), (args.drct, "drct_sha256")]):
        parser.error("Weights differ from the pilot")
    with Image.open(args.image) as source:
        if source.size != (64, 64):
            parser.error("This development experiment expects a 64x64 LR crop")
        lr = source.convert("RGB")
    if args.output.exists():
        parser.error("Use a new PNG output")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    low = np.asarray(lr)
    if fast_key == "rlfn":
        fast = predict_rlfn(load_model(RLFNNTIRE(), args.fast), low)
    else:
        fast = predict(load_model(CompactSR(), args.fast), low)
    region = choose(descriptors(lr, fast), result["selector"])
    output = refine(load_model(DRCTLarge(), args.drct), low, fast, region)
    with args.output.open("xb") as f:
        output.save(f, format="PNG")
    print(region)


if __name__ == "__main__":
    main()
