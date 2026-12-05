"""Convert the released DRCT-L x4 EMA weights, using separate Torch and MindSpore environments."""
import argparse
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np


SOURCE_SHA256 = "a99044c0275699d1a296ae21b8f322fa8c65d7b9be2213ee2a3dcc280ab8d64b"


def export_ema(source, destination):
    import torch
    from safetensors.numpy import save_file

    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Input differs from the released DRCT-L_X4.pth checkpoint")
    state = torch.load(source, map_location="cpu", weights_only=True)["params_ema"]
    save_file({name: tensor.numpy() for name, tensor in state.items()}, destination,
              metadata={"source_sha256": SOURCE_SHA256, "state": "params_ema"})


def torch_name(name):
    name = re.sub(r"\.blocks\.(\d+)\.", lambda m: f".swin{int(m[1])+1}.", name)
    name = re.sub(r"\.adjust\.(\d+)\.", lambda m: f".adjust{int(m[1])+1}.", name)
    name = name.replace("patch_norm.", "patch_embed.norm.").replace(".fc", ".mlp.fc")
    return name.replace(".gamma", ".weight").replace(".beta", ".bias")


def convert(source, destination):
    import mindspore as ms
    from safetensors import safe_open
    from drct_l import DRCTLarge, relative_indices, shifted_mask

    model = DRCTLarge()
    indices = relative_indices()
    mask = shifted_mask(64, 64)
    with safe_open(source, framework="np") as data:
        if data.metadata() != {"source_sha256": SOURCE_SHA256, "state": "params_ema"}:
            raise ValueError("Unexpected source or parameter group")
        pending = set(data.keys())
        for name, param in model.parameters_and_names():
            key = torch_name(name)
            array = data.get_tensor(key)
            if array.shape != param.shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Invalid weights for {name}")
            param.set_data(ms.Tensor(array))
            pending.remove(key)
        for group in range(12):
            for block in range(1, 6):
                prefix = f"layers.{group}.swin{block}"
                key = prefix + ".attn.relative_position_index"
                np.testing.assert_array_equal(data.get_tensor(key), indices)
                pending.remove(key)
                if block in (2, 4):
                    key = prefix + ".attn_mask"
                    np.testing.assert_array_equal(data.get_tensor(key), mask)
                    pending.remove(key)
        if pending:
            raise ValueError(f"Unexpected source tensors: {sorted(pending)}")
    ms.save_checkpoint(model, str(destination))
    print(f"Converted {len(model.trainable_params())} parameter tensors and verified 84 attention buffers.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "convert"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    suffix = ".safetensors" if args.action == "export" else ".ckpt"
    if args.output.suffix != suffix or args.output.exists():
        parser.error(f"Expected a new {suffix} output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        temp = Path(work) / args.output.name
        if args.action == "export":
            export_ema(args.input, temp)
        else:
            convert(args.input, temp)
        temp.rename(args.output)


if __name__ == "__main__":
    main()
