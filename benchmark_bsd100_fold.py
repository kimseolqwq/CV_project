"""Compare frozen ×4 DRCT checkpoints on all 100 BSD images, with resumable PNG outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
from pathlib import Path

import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from region_pilot import digest, load_model

IDS = tuple(range(1, 101))


def stem(i):
    return f"img_{i:03}_SRF_4"


def verify_inputs(pairs, manifest):
    files = {r["path"]: r for r in json.loads(manifest.read_text())["files"]}
    expected = {f"{stem(i)}_{kind}.png" for i in IDS for kind in ("LR", "HR")}
    if expected != {p.name for p in pairs.glob("*.png")}:
        raise ValueError("expected the complete BSD100 x4 LR/HR pairs")
    for name in expected:
        path = pairs / name
        row = files[f"BSD100/image_SRF_4/{name}"]
        if digest(path) != row["sha256"]:
            raise ValueError(path)


def run_arm(arm, checkpoint, pairs, cache, coefficients=None):
    import mindspore as ms
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    folder = cache / arm
    folder.mkdir(exist_ok=True)
    journal = folder / "outputs.json"
    rows = json.loads(journal.read_text()) if journal.exists() else {}
    model = None
    for i in IDS:
        key = stem(i)
        dest = folder / f"{key}_SR.png"
        if key in rows and dest.exists() and digest(dest) == rows[key]:
            continue
        if model is None:
            model = load_model(DRCTLarge(fold_projections=(arm != "original")), checkpoint)
            if coefficients is not None:
                from drct_polyphase_tail import install_polyphase_tail
                model = install_polyphase_tail(model, coefficients)
        with Image.open(pairs / f"{key}_LR.png") as im:
            low = np.asarray(im.convert("RGB"))
        result = predict_drct(model, low)
        if result.size != (4 * low.shape[1], 4 * low.shape[0]):
            raise ValueError(key)
        tmp = dest.with_suffix(".tmp")
        result.save(tmp, format="PNG")
        tmp.replace(dest)
        rows[key] = digest(dest)
        save_record(journal, rows)
        if i % 10 == 0:
            print(arm, i, flush=True)


def collect(pairs, cache, metadata, arms=("original", "folded")):
    rows = {}
    checksums = {arm: json.loads((cache/arm/"outputs.json").read_text()) for arm in arms}
    for i in IDS:
        key = stem(i)
        with Image.open(pairs / f"{key}_HR.png") as im:
            high = im.convert("RGB")
        scores, pixels = {}, {}
        for arm, hashes in checksums.items():
            path = cache / arm / f"{key}_SR.png"
            if digest(path) != hashes[key]:
                raise ValueError(path)
            with Image.open(path) as im:
                scores[arm] = list(map(float, metrics(high, im)))
                pixels[arm] = np.asarray(im, dtype=np.int16)
        err = np.abs(pixels["folded"] - pixels["original"])
        delta = np.subtract(scores["folded"], scores["original"])
        rows[key] = {"scores": scores, "delta": delta.tolist(), "hr_wh": list(high.size),
                     "output_sha256": {arm: hashes[key] for arm, hashes in checksums.items()},
                     "changed_channels": int(np.count_nonzero(err)), "max_uint8_error": int(err.max())}
        if "polyphase" in arms:
            comparisons = {}
            for baseline in ("original","folded"):
                diff = np.abs(pixels["polyphase"] - pixels[baseline])
                comparisons[baseline] = {"delta":np.subtract(scores["polyphase"],scores[baseline]).tolist(),
                                         "changed_channels":int(np.count_nonzero(diff)),
                                         "max_uint8_error":int(diff.max())}
            rows[key]["polyphase_vs"] = comparisons
    means = {arm: np.mean([r["scores"][arm] for r in rows.values()], axis=0).tolist() for arm in checksums}
    return {**metadata, "metrics": ["PSNR-Y dB", "SSIM-Y"], "image_count": len(rows),
            "mean": means, "mean_delta": np.subtract(means["folded"], means["original"]).tolist(),
            "changed_channels": sum(r["changed_channels"] for r in rows.values()),
            "total_channels": sum(3*r["hr_wh"][0]*r["hr_wh"][1] for r in rows.values()),
            "max_uint8_error": max(r["max_uint8_error"] for r in rows.values()), "rows": rows}


def main():
    import mindspore as ms
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pairs", "manifest", "fold_profile", "original", "folded", "cache", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--polyphase",type=Path)
    p.add_argument("--probe",type=Path)
    p.add_argument("--baseline-result",type=Path)
    a = p.parse_args()
    if any((a.polyphase,a.probe,a.baseline_result)) and not all((a.polyphase,a.probe,a.baseline_result)):
        p.error("provide the frozen kernel, its probe and the completed baseline result together")
    verify_inputs(a.pairs, a.manifest)
    profile = json.loads(a.fold_profile.read_text())
    hashes = {f"{arm}_sha256": digest(getattr(a, arm)) for arm in ("original", "folded")}
    if any(profile[k] != h for k, h in hashes.items()):
        raise ValueError("checkpoint pair differs from verified fold")
    metadata = {"dataset":"BSD100 x4", "device":"CPU", "mindspore":ms.__version__,
                "protocol":"FP32, single view, full image, RGB uint8, Y with four-HR-pixel shave",
                "manifest_sha256":digest(a.manifest), **hashes,
                "implementation":{n: digest(Path(__file__).with_name(n)) for n in ("drct_l.py","evaluate_set14.py")}}
    a.cache.mkdir(parents=True, exist_ok=True)
    with (a.cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = a.cache / "protocol.json"
        if meta.exists() and json.loads(meta.read_text()) != metadata:
            raise ValueError("different cache protocol")
        if not meta.exists():
            if any((a.cache / arm).exists() for arm in ("original", "folded")):
                raise ValueError("cache missing protocol")
            save_record(meta, metadata)
        if a.polyphase:
            reference = json.loads(a.baseline_result.read_text())
            if any(reference.get(k) != v for k,v in metadata.items()) or a.output == a.baseline_result:
                raise ValueError("mismatched baseline record or destination")
            for arm in ("original","folded"):
                journal = json.loads((a.cache/arm/"outputs.json").read_text())
                for i in IDS:
                    key = stem(i)
                    if digest(a.cache/arm/f"{key}_SR.png") != journal[key] or journal[key] != reference["rows"][key]["output_sha256"][arm]:
                        raise ValueError(f"baseline image mismatch: {arm} {key}")
            probe = json.loads(a.probe.read_text())
            kernel_hash = digest(a.polyphase)
            if probe["coefficients_sha256"] != kernel_hash or probe["folded_sha256"] != metadata["folded_sha256"]:
                raise ValueError("unverified kernel")
            specification = {**metadata, "coefficients_sha256":kernel_hash,
                             "polyphase_source_sha256":digest(Path(__file__).with_name("drct_polyphase_tail.py")),
                             "baseline_result_sha256":digest(a.baseline_result)}
            spec = a.cache/"polyphase-protocol.json"
            if spec.exists() and json.loads(spec.read_text()) != specification:
                raise ValueError("different polyphase protocol")
            if not spec.exists() and (a.cache/"polyphase").exists():
                raise ValueError("missing polyphase protocol")
            if a.output.exists() and any(json.loads(a.output.read_text()).get(k) != v for k,v in specification.items()):
                raise ValueError("unrelated result file")
            save_record(spec,specification)
            run_arm("polyphase",a.folded,a.pairs,a.cache,a.polyphase)
            result = collect(a.pairs,a.cache,specification,("original","folded","polyphase"))
            for baseline in ("original","folded"):
                result.setdefault("polyphase_vs",{})[baseline] = {
                    "mean_delta":np.subtract(result["mean"]["polyphase"],result["mean"][baseline]).tolist(),
                    "changed_channels":sum(r["polyphase_vs"][baseline]["changed_channels"] for r in result["rows"].values()),
                    "max_uint8_error":max(r["polyphase_vs"][baseline]["max_uint8_error"] for r in result["rows"].values())}
            save_record(a.output,result)
            return
        if a.output.exists() and any(json.loads(a.output.read_text()).get(k) != v for k,v in metadata.items()):
            raise ValueError("unrelated result file")
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(run_arm, arm, getattr(a,arm), a.pairs, a.cache) for arm in ("original","folded")]
            for job in jobs:
                job.result()
        save_record(a.output, collect(a.pairs, a.cache, metadata))


if __name__ == "__main__":
    main()
