"""Serialize frozen HAT-L weights and existing calibration output without running a model."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image


IDS = ("0804", "0816", "0828", "0840", "0852", "0876", "0888", "0900")
PUBLIC_WEIGHTS_SHA = "5992bd38522f2b8faf11ea4bd8ee08de92465bb66892166576999afc36d60043"
CALIBRATION_SHA = "4f914473987136ec7ead0fc2e2f81d644cd4a4f737271cdeff5735c17eba8efa"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_paths(image_id):
    return (f"DIV2K_valid_LR_bicubic/X4/{image_id}x4.png", f"DIV2K_valid_HR/{image_id}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.project / "references/HAT-L_SRx4_ImageNet-pretrain.pth"
    runs = args.project / "runs/drct-large-teacher-selection"
    if digest(source) != PUBLIC_WEIGHTS_SHA or digest(runs / "0802-hat_l.npy") != CALIBRATION_SHA:
        raise ValueError("Frozen teacher or calibration output differs")
    args.output.mkdir(parents=True, exist_ok=True)
    data = args.project / "data/DIV2K"
    converted = args.output / "hat-l-ema.npz"
    # Export from already acquired official EMA weights. No model is instantiated.
    import torch

    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)["params_ema"]
    if len(state) != 1710:
        raise ValueError("Unexpected number of checkpoint entries")
    with converted.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **{key: value.detach().numpy() for key, value in state.items()})
    converted.with_suffix(".tmp").replace(converted)
    with np.load(converted, allow_pickle=False) as packed:
        if set(packed.files) != set(state) or any(not np.array_equal(packed[key], tensor.numpy())
                                                  for key, tensor in state.items()):
            raise ValueError("EMA serialization differs from source")

    old = json.loads((runs / "protocol.json").read_text())["inputs"]["0802"]
    with Image.open(data / image_paths("0802")[0]) as source_image:
        x, y = old["lr_xy"]
        calibration = np.asarray(source_image.convert("RGB").crop((x, y, x + 128, y + 128)))
    calibration_sha = hashlib.sha256(calibration.tobytes()).hexdigest()
    if calibration_sha != old["lr_sha256"]:
        raise ValueError("Calibration LR pixels differ")
    np.save(args.output / "calibration-lr.npy", calibration)
    copyfile(runs / "0802-hat_l.npy", args.output / "calibration-hat.npy")
    pairs = {image_id: {name: digest(data / name) for name in image_paths(image_id)} for image_id in IDS}
    record = {"official_ema_sha256": PUBLIC_WEIGHTS_SHA, "converted_ema_sha256": digest(converted),
              "calibration_lr_pixel_sha256": calibration_sha, "calibration_prediction_sha256": CALIBRATION_SHA,
              "div2k_pairs": pairs}
    (args.output / "protocol.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
