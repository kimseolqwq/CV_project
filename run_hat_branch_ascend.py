"""Pack a HAT spatial branch pilot locally, or run its two matched arms with MindSpore."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pack(project, destination):
    import torch
    from torch import nn
    from benchmark_hat_polyphase import load_hat, PolyphaseTail
    from train_hat_spatial_branch import SEED, SpatialResidual, Y
    record = project / "CV_project/results/hat_spatial_branch_cpu.json"
    result = json.loads(record.read_text())
    cache = project / "runs/hat-spatial-branch"
    manifest = cache / "cache.json"
    if checksum(manifest) != result["train_manifest_sha256"]:
        raise ValueError("Training manifest mismatch")
    samples = json.loads(manifest.read_text())["train"]
    ids = list(samples)
    data = {}
    for i, k in enumerate(ids):
        path = cache / f"train-{k}.npz"
        if checksum(path) != samples[k]["sha256"]:
            raise ValueError(k)
        with np.load(path) as z:
            for name in z.files:
                if i == 0:
                    data[name] = np.empty((len(ids), *z[name].shape), np.float32)
                data[name][i] = z[name]
    steps = result["arms"]["hr"]["steps"]
    data["order"] = np.array([[ids.index(k) for k in step["ids"]] for step in steps], np.int32)
    torch.set_num_threads(3)
    model, _ = load_hat(project / "references")
    with torch.no_grad():
        tail = PolyphaseTail(nn.Sequential(model.upsample, model.conv_last))
        # Luminance commutes with the linear polyphase reconstruction of the residual.
        rgb_kernel = tail.interior[0].weight.reshape(3, 16, 64, 5, 5)
        data["kernel"] = (rgb_kernel * Y.reshape(3, 1, 1, 1, 1)).sum(0).numpy()
    torch.manual_seed(SEED)
    branch = SpatialResidual()
    for name, val in branch.state_dict().items():
        data[name] = val.numpy()
    destination.mkdir(parents=True, exist_ok=True)
    bank = destination / "training.npz"
    np.savez(bank, **data)
    script = Path(__file__).resolve()
    info = {"training_sha256": checksum(bank), "source_sha256": checksum(script), "ids": ids,
            "seed": SEED, "torch_result_sha256": checksum(record)}
    meta = destination / "protocol.json"
    meta.write_text(json.dumps(info, indent=2))
    output = destination / "hat-branch-training.tar.gz"
    with tarfile.open(output, "w:gz", compresslevel=2) as tar:
        for p in (bank, meta, script):
            tar.add(p, arcname=p.name)
    print(f"{output} {checksum(output)}", flush=True)


def run(root, out, device, steps):
    import mindspore as ms
    from mindspore import nn, ops
    if not 1 <= steps <= 64:
        raise ValueError("steps must be 1 through 64")
    out.mkdir(parents=True, exist_ok=False)
    info = json.loads((root / "protocol.json").read_text())
    bank = root / "training.npz"
    if checksum(bank) != info["training_sha256"] or checksum(Path(__file__)) != info["source_sha256"]:
        raise ValueError("Cloud kit checksum mismatch")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=device)
    if device == "CPU":
        ms.set_context(runtime_num_threads=3)
    data = dict(np.load(bank))
    kernel = ms.Tensor(data["kernel"])

    class Branch(nn.Cell):
        def __init__(self):
            super().__init__()
            self.layers = nn.CellList()
            for n in (0, 2, 4):
                w, b = (data[f"body.{n}.{t}"] for t in ("weight", "bias"))
                self.layers.append(nn.Conv2d(w.shape[1], w.shape[0], w.shape[2], pad_mode="pad",
                                             padding=w.shape[2]//2, has_bias=True,
                                             weight_init=ms.Tensor(w), bias_init=ms.Tensor(b)))
            self.act = nn.GELU(approximate=False)

        def construct(self, x):
            x = self.act(self.layers[0](x))
            return self.layers[2](self.act(self.layers[1](x)))[:, :, 1:-1, 1:-1]

    result = {"device": device, "mindspore": ms.__version__, "protocol": info, "arms": {}}
    for arm in ("hr", "distill"):
        net = Branch()
        opt = nn.Adam(net.trainable_params(), learning_rate=1e-4, eps=1e-8)

        def loss_fn(feat, hr, teacher):
            correction = ops.pixel_shuffle(ops.conv2d(net(feat), kernel), 4)
            scale = ops.maximum(hr.square().mean((1, 2, 3)), ms.Tensor(1/255**2, ms.float32))
            h = (hr+correction).square().mean((1, 2, 3)) / scale
            if arm == "hr":
                return h.mean()
            t = (teacher+correction).square().mean((1, 2, 3)) / scale
            return (h + t).mean()*.5

        grad = ms.value_and_grad(loss_fn, None, opt.parameters)
        losses = []
        for batch in data["order"][:steps]:
            args = [ms.Tensor(data[k][batch]) for k in ("feature", "hr_error", "teacher_error")]
            loss, gradients = grad(*args)
            opt(gradients)
            losses.append(float(loss.asnumpy()))
            if not np.isfinite(losses[-1]):
                raise ArithmeticError("Nonfinite loss")
        ckpt = out / f"{arm}.npz"
        np.savez(ckpt, **{f"body.{n}.{t}": getattr(layer,t).asnumpy() for n,layer in zip((0,2,4),net.layers)
                          for t in ("weight","bias")})
        result["arms"][arm] = {"losses": losses, "steps": steps, "sha256": checksum(ckpt)}
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(device, arm, steps, losses[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser("pack")
    p.add_argument("project", type=Path)
    p.add_argument("destination", type=Path)
    p = actions.add_parser("run")
    p.add_argument("kit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["CPU", "Ascend"], default="Ascend")
    p.add_argument("--steps", type=int, default=64)
    a = parser.parse_args()
    if a.action == "pack":
        pack(a.project, a.destination)
    else:
        run(a.kit, a.output, a.device, a.steps)
