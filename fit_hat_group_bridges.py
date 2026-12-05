"""Fit reduced-rank residual maps to four frozen HAT-L groups and measure single-pass transfer."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from benchmark_hat_polyphase import PolyphaseTail, checked, inputs, profile
from probe_hat_complement import digest, load_hat, score

REPLACED = (2, 5, 8, 10)
RANK = 16


class Skip(nn.Module):
    def forward(self, tokens, size, params):
        return tokens


class Bridge(nn.Module):
    def __init__(self, left, right, bias):
        super().__init__()
        self.down = nn.Linear(left.shape[0], left.shape[1], bias=False)
        self.up = nn.Linear(right.shape[0], right.shape[1])
        self.down.weight.copy_(torch.from_numpy(left.T))
        self.up.weight.copy_(torch.from_numpy(right.T))
        self.up.bias.copy_(torch.from_numpy(bias))

    def forward(self, tokens, size, params):
        return tokens + self.up(self.down(tokens))


def fit(pairs):
    a, b = (np.concatenate(values).astype(np.float64) for values in zip(*pairs))
    ax, by = a.mean(0), b.mean(0)
    x, y = a - ax, b - by
    gram = x.T @ x
    ridge = .1 * np.trace(gram) / len(gram)
    chol = np.linalg.cholesky(gram + ridge*np.eye(len(gram)))
    whitened = np.linalg.solve(chol, x.T @ y)
    u, singular, v = np.linalg.svd(whitened, full_matrices=False)
    left = np.linalg.solve(chol.T, u[:, :RANK])
    right = singular[:RANK, None] * v[:RANK]
    bias = by - (ax @ left) @ right
    err = (a @ left) @ right + bias - b
    stats = {"tokens": len(a), "ridge": float(ridge),
             "training_residual_sse_fraction": float(np.square(err).sum()/np.square(b).sum())}
    return (left, right, bias), stats


@torch.inference_mode()
def main(project):
    torch.set_num_threads(3)
    model, meta = load_hat(project / "references")
    results = project / "CV_project/results"
    cache = project / "runs/hat-group-bridges"
    cache.mkdir(parents=True, exist_ok=True)
    teacher = json.loads((results / "drct_hat_complement_cpu.json").read_text())
    source = checked(project / "runs/drct-relation-pair/protocol.json", teacher["protocol"]["protocol_sha256"])
    protocol = json.loads(source.read_text())
    low = np.load(checked(project / "runs/drct-full64/stream/lr.npy", protocol["stream_sha256"]["lr.npy"]),
                  mmap_mode="r")
    artifact = cache / "rank16.npz"
    journal = cache / "fit.json"
    spec = {"source_sha256": digest(Path(__file__)), "teacher": meta, "protocol_sha256": digest(source),
            "tail_source_sha256": digest(Path(__file__).with_name("benchmark_hat_polyphase.py")),
            "rank": RANK, "replaced_groups": [i+1 for i in REPLACED], "torch": str(torch.__version__)}
    if journal.exists():
        fit_record = json.loads(journal.read_text())
        if fit_record["spec"] != spec:
            raise ValueError("Changed training program or data")
        checked(artifact, fit_record["artifact_sha256"])
    else:
        pairs = {i: [] for i in REPLACED}

        def collector(i):
            def save(layer, args, out):
                x = args[0]
                size = args[1]
                def sample(t):
                    grid = t.reshape(1, *size, -1)
                    return grid[0, 16:48:2, 16:48:2].reshape(256, -1).numpy().copy()
                pairs[i].append((sample(x), sample(out-x)))
            return save

        hooks = [model.layers[i].register_forward_hook(collector(i)) for i in REPLACED]
        try:
            for k in protocol["train"]:
                model(torch.from_numpy(low[protocol["steps"][k]].astype(np.float32)/255))
        finally:
            for h in hooks:
                h.remove()
        arrays, stats = {}, {}
        for i in REPLACED:
            factors, stats[i] = fit(pairs[i])
            for name, arr in zip(("left", "right", "bias"), factors):
                arrays[f"{i}_{name}"] = arr.astype(np.float32)
        np.savez(artifact, **arrays)
        fit_record = {"spec": spec, "groups": stats, "artifact_sha256": digest(artifact)}
        journal.write_text(json.dumps(fit_record, indent=2))
    tail = PolyphaseTail(nn.Sequential(model.upsample, model.conv_last))
    model.upsample, model.conv_last = tail, nn.Identity()
    base = json.loads((results / "hat_standard_polyphase_cpu.json").read_text())
    out = results / "hat_group_bridges_cpu.json"
    record = {"fit": fit_record, "rows": {}, "cost": {}}
    for arm in ("skip", "bridge"):
        with np.load(artifact) as z:
            for i in REPLACED:
                model.layers[i] = Skip() if arm == "skip" else Bridge(*(z[f"{i}_{t}"] for t in ("left", "right", "bias")))
        record["cost"][arm] = profile(model)
        for k, lr, hr, halo, drct in inputs(project, "hold", results):
            x = torch.from_numpy(lr.transpose(2, 0, 1).copy()).float().unsqueeze(0)/255
            mid = slice(halo, -halo)
            pred = model(x)[0, :, mid, mid].numpy().copy()
            dest = cache / f"{arm}-{k}.npy"
            np.save(dest, pred)
            gt = Image.fromarray(hr[mid, mid])
            row = record["rows"].setdefault(k, {"drct": drct, "six_group": base["rows"]["hold"][k]["polyphase"],
                                                "teacher": teacher["rows"][k]["hat"]})
            row[arm] = score(gt, pred)
            row[f"{arm}_sha256"] = digest(dest)
        print(arm, flush=True)
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    main(parser.parse_args().project)
