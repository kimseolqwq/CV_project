"""Train matched frozen-backbone HAT residual branches and evaluate fixed endpoints."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from benchmark_hat_polyphase import PolyphaseTail, checked, inputs, load_hat, profile
from probe_hat_complement import digest, load_hat as load_teacher, score


SEED = 120210
Y = torch.tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1) / 255


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def tensor(rgb):
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255


class SpatialResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(64, 8, 1), nn.GELU(), nn.Conv2d(8, 8, 3, padding=1),
                                  nn.GELU(), nn.Conv2d(8, 64, 1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        return x + self.body(x)


def training_inputs(project, protocol):
    stream = project / "runs/drct-full64/stream"
    low, high = [np.load(checked(stream / name, protocol["stream_sha256"][name]), mmap_mode="r")
                 for name in ("lr.npy", "hr.npy")]
    for k in protocol["train"]:
        i = protocol["steps"][k]
        yield k, low[i, 0].transpose(1, 2, 0), high[i, 0].transpose(1, 2, 0), {"stream_index": i}
    rng = np.random.default_rng(SEED)
    allowed = sorted(set(range(1, 801)) - {int(k) for k in protocol["train"] + protocol["hold"]})
    for n in rng.choice(allowed, 48, replace=False):
        k = f"{n:04d}"
        root = project / "data/DIV2K"
        with Image.open(root / f"DIV2K_train_LR_bicubic/X4/{k}x4.png") as im:
            x, y = [int(rng.integers(0, dim-64+1)) for dim in im.size]
            lr = np.array(im.crop((x, y, x+64, y+64)).convert("RGB"))
        with Image.open(root / f"DIV2K_train_HR/{k}.png") as im:
            hr = np.array(im.crop((4*x, 4*y, 4*x+256, 4*y+256)).convert("RGB"))
        yield k, lr, hr, {"lr_xy": [x, y]}


@torch.no_grad()
def prepare(project, cache, model, teacher, ref, protocol, journal):
    features = []
    hook = model.upsample.register_forward_pre_hook(lambda _, args: features.append(args[0]))
    samples = {}
    try:
        for k, lr, hr, pos in training_inputs(project, protocol):
            dest = cache / f"train-{k}.npz"
            info = {**pos, "lr_sha256": hashlib.sha256(lr.tobytes()).hexdigest(),
                    "hr_sha256": hashlib.sha256(hr.tobytes()).hexdigest()}
            saved = journal["train"].get(k)
            if saved is None or not dest.exists() or saved["sha256"] != digest(dest):
                x = tensor(lr)
                base = model(x)[:, :, 64:-64, 64:-64]
                feat = features.pop()[:, :, 13:-13, 13:-13]
                if k in protocol["train"]:
                    old = project / f"runs/hat-complement/{k}.npy"
                    t = np.load(checked(old, ref["rows"][k]["sha256"]))
                else:
                    t = teacher(x)[0, :, 64:-64, 64:-64].numpy()
                hr_center = tensor(hr)[:, :, 64:-64, 64:-64]
                y_hr = ((base - hr_center) * Y).sum(1)
                y_teacher = ((base - torch.from_numpy(t)[None]) * Y).sum(1)
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, feature=feat[0].numpy(), hr_error=y_hr.numpy(), teacher_error=y_teacher.numpy())
                tmp.replace(dest)
                journal["train"][k] = {"sha256": digest(dest), "input": info}
                dump(cache / "cache.json", journal)
                print("feature", len(journal["train"]), k, flush=True)
            elif saved["input"] != info:
                raise ValueError(f"Training data changed for {k}")
            with np.load(dest) as arr:
                samples[k] = tuple(torch.from_numpy(arr[n].copy()) for n in ("feature", "hr_error", "teacher_error"))
    finally:
        hook.remove()
    assert len(samples) == 64 and not set(samples).intersection(protocol["hold"])
    return samples


def train(initial, samples, tail, name, cache):
    net = deepcopy(initial)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    kernel = tail.interior[0].weight.detach()
    rng = np.random.default_rng(SEED)
    log = []
    for epoch in range(4):
        for keys in rng.permutation(list(samples)).reshape(-1, 4):
            feat, hr, teacher = (torch.stack(v) for v in zip(*(samples[k] for k in keys)))
            correction = net.body(feat)[:, :, 1:-1, 1:-1]
            rgb = nn.functional.pixel_shuffle(nn.functional.conv2d(correction, kernel), 4)
            delta = (rgb * Y).sum(1, keepdim=True)
            scale = hr.square().mean((1, 2, 3)).clamp_min(1/255**2)
            h = (delta + hr).square().mean((1, 2, 3)) / scale
            t = (delta + teacher).square().mean((1, 2, 3)) / scale
            loss = h.mean() if name == "hr" else .5*(h+t).mean()
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite training loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            log.append({"ids": keys.tolist(), "objective": loss.item()})
    path = cache / f"{name}.pth"
    tmp = path.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)
    return {"sha256": digest(path), "steps": log}


@torch.no_grad()
def evaluate(project, cache, model, init, arms, reference, result):
    tail = model.upsample
    for arm in ("zero", "hr", "distill"):
        net = deepcopy(init)
        if arm != "zero":
            path = checked(cache / f"{arm}.pth", arms[arm]["sha256"])
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.upsample = tail if arm == "zero" else nn.Sequential(net, tail)
        result["cost"][arm] = profile(model)
        for split in ("hold", "valid"):
            rows = result["rows"].setdefault(split, {})
            for k, lr, hr, halo, drct in inputs(project, split, project / "CV_project/results"):
                mid = slice(halo, -halo)
                pred = model(tensor(lr))[0, :, mid, mid].numpy().copy()
                dest = cache / f"{split}-{k}-{arm}.npy"
                np.save(dest, pred)
                row = rows.setdefault(k, {"drct": drct, "standard": reference["rows"][split][k]["standard"]})
                row[arm] = score(Image.fromarray(hr[mid, mid]), pred)
                if arm == "zero":
                    np.testing.assert_allclose(row[arm], reference["rows"][split][k]["polyphase"], atol=1e-10, rtol=0)
                row[arm + "_sha256"] = digest(dest)
            print("scored", split, arm, flush=True)
    model.upsample = tail


def main(project):
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    cache = project / "runs/hat-spatial-branch"
    cache.mkdir(parents=True, exist_ok=True)
    results = project / "CV_project/results"
    model, meta = load_hat(project / "references")
    teacher, teacher_meta = load_teacher(project / "references")
    with torch.no_grad():
        tail = PolyphaseTail(nn.Sequential(model.upsample, model.conv_last))
        model.upsample, model.conv_last = tail, nn.Identity()
    model.requires_grad_(False)
    ref = json.loads((results / "drct_hat_complement_cpu.json").read_text())
    protocol_path = checked(project / "runs/drct-relation-pair/protocol.json", ref["protocol"]["protocol_sha256"])
    protocol = json.loads(protocol_path.read_text())
    assert model.img_range == 1 and teacher.img_range == 1
    spec = {"seed": SEED, "standard": meta, "teacher": teacher_meta, "torch": str(torch.__version__),
            "protocol": digest(protocol_path), "source": digest(Path(__file__)),
            "tail_source": digest(Path(__file__).with_name("benchmark_hat_polyphase.py"))}
    jp = cache / "cache.json"
    journal = json.loads(jp.read_text()) if jp.exists() else {"spec": spec, "train": {}}
    if journal["spec"] != spec:
        raise ValueError("Different cache protocol")
    samples = prepare(project, cache, model, teacher, ref, protocol, journal)
    del teacher
    torch.manual_seed(SEED)
    initial = SpatialResidual()
    arms = {name: train(initial, samples, tail, name, cache) for name in ("hr", "distill")}
    reference = json.loads((results / "hat_standard_polyphase_cpu.json").read_text())
    result = {"spec": spec, "train_manifest_sha256": digest(jp), "arms": arms, "cost": {}, "rows": {}}
    evaluate(project, cache, model, initial, arms, reference, result)
    dump(results / "hat_spatial_branch_cpu.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    main(parser.parse_args().project)
