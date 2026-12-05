"""Measure released HAT on the complete Set14 x4 inputs used by the DRCT-L reference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from benchmark_hat_polyphase import inputs, load_hat
from evaluate_set14 import metrics
from probe_hat_complement import digest


@torch.inference_mode()
def main(project):
    torch.set_num_threads(3)
    model, meta = load_hat(project / "references")
    cache = project / "runs/hat-standard-set14"
    cache.mkdir(parents=True, exist_ok=True)
    results = project / "CV_project/results"
    out = results / "hat_standard_set14_cpu.json"
    spec = {"model": meta, "script": digest(Path(__file__)), "torch": str(torch.__version__),
            "reference": digest(results/"drct_projection_fold_set14.json"),
            "inputs_script": digest(Path(__file__).with_name("benchmark_hat_polyphase.py")),
            "metric_script": digest(Path(__file__).with_name("evaluate_set14.py"))}
    record = json.loads(out.read_text()) if out.exists() else {"spec": spec, "rows": {}}
    if record["spec"] != spec:
        raise ValueError("Benchmark inputs or code changed")
    rows = record["rows"]
    for k, lr, hr, _, reference in inputs(project, "set14", results):
        dest = cache / f"{k}_SRF_4_SR.png"
        ih, gh = [hashlib.sha256(a.tobytes()).hexdigest() for a in (lr, hr)]
        if k in rows and dest.exists() and digest(dest) == rows[k]["sha256"]:
            if (ih, gh) != (rows[k]["lr_sha256"], rows[k]["hr_sha256"]):
                raise ValueError(f"Changed image {k}")
            continue
        h, w = lr.shape[:2]
        if hr.shape != (4*h, 4*w, 3):
            raise ValueError(f"Incorrect x4 pair {k}")
        x = torch.from_numpy(lr.transpose(2, 0, 1).copy()[None]).float()/255
        window = model.window_size
        x = torch.nn.functional.pad(x, (0, (-w) % window, 0, (-h) % window), mode="reflect")
        rgb = model(x)[0, :, :4*h, :4*w].permute(1, 2, 0).numpy()
        if not np.isfinite(rgb).all():
            raise ArithmeticError(k)
        image = Image.fromarray(np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8))
        image.save(dest)
        rows[k] = {"standard": list(map(float, metrics(Image.fromarray(hr), image))), "drct": reference,
                   "lr_hw": [h, w], "lr_sha256": ih, "hr_sha256": gh, "sha256": digest(dest)}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(out)
        print(k, flush=True)
    assert len(rows) == 14


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    main(parser.parse_args().project)
