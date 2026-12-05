"""Compare original DRCT-L and folded DRCT-L with fused attention on Ascend."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, WINDOW, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fused_attention import FusedWindowAttention, infer
from region_pilot import digest, load_model


DATASET_SIZES = {"Set14": 14, "BSD100": 100, "Urban100": 100}
ARMS = ("original", "fused")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("dataset", choices=DATASET_SIZES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    kit = args.prior / "kit"
    fold = json.loads((kit / "drct_projection_fold_cpu.json").read_text())
    tail = json.loads((kit / "drct_upsample_fold_probe_cpu.json").read_text())
    weights = {
        "original": args.prior / "drct-l-ema.ckpt",
        "folded": args.prior / "teacher-folded.ckpt",
        "kernel": kit / "upsample-interior.npz",
    }
    hashes = {name: digest(path) for name, path in weights.items()}
    if hashes != {"original": fold["original_sha256"], "folded": fold["folded_sha256"],
                  "kernel": tail["coefficients_sha256"]}:
        raise ValueError("Unexpected checkpoint or reconstruction kernel")
    pairs_dir = args.data / args.dataset / "image_SRF_4"
    pairs = {}
    for number in range(1, DATASET_SIZES[args.dataset] + 1):
        stem = f"img_{number:03}_SRF_4"
        pairs[stem] = [pairs_dir / f"{stem}_{kind}.png" for kind in ("LR", "HR")]

    fingerprint = {
        "dataset": args.dataset, "device": "Ascend", "mindspore": ms.__version__, "weights": hashes,
        "source_sha256": digest(Path(__file__)),
        "pairs_sha256": {stem: [digest(path) for path in files] for stem, files in pairs.items()},
        "timing_scope": "in-memory RGB to quantized host RGB, cached mask, batch 1",
    }
    if args.output.exists():
        record = json.loads(args.output.read_text())
        if fingerprint != record["provenance"]:
            raise ValueError("Existing records were produced with different inputs or code")
    else:
        record = {"provenance": fingerprint, "rows": {}}

    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    original = load_model(DRCTLarge(), weights["original"])
    fused = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), weights["folded"]), weights["kernel"])
    for layer in fused.layers:
        for block in layer.blocks:
            block.attn = FusedWindowAttention(block.attn)
    fused.set_train(False)
    models = {"original": original, "fused": fused}
    record["parameters"] = {name: sum(p.size for p in model.trainable_params())
                            for name, model in models.items()}

    areas = []
    for stem, (lr, _) in pairs.items():
        with Image.open(lr) as image:
            areas.append((image.width * image.height, stem))
    ordered = [stem for _, stem in sorted(areas)]
    timed = {ordered[index] for index in (0, len(ordered)//2, len(ordered)-1)}
    for stem, (lr, hr) in pairs.items():
        if stem in record["rows"]:
            continue
        with Image.open(lr) as image:
            low = np.asarray(image.convert("RGB"))
        with Image.open(hr) as image:
            high = image.convert("RGB")
        h, w = low.shape[:2]
        if high.size != (4*w, 4*h):
            raise ValueError(f"{stem}: LR and HR dimensions do not match")
        padded = tuple(size + (-size) % WINDOW for size in (h, w))
        additive = shifted_mask(*padded)
        masks = (ms.Tensor(additive), ms.Tensor(additive[:, None] < 0), None)

        def predict(arm):
            return infer(models[arm], low, masks, fused=arm == "fused")

        scores = {arm: list(map(float, metrics(high, Image.fromarray(predict(arm))))) for arm in ARMS}
        row = {"lr_hw": [h, w], "scores": scores}
        if stem in timed:
            timings = {arm: [] for arm in ARMS}
            for repeat in range(8):
                for arm in (ARMS if repeat % 2 == 0 else ARMS[::-1]):
                    ms.runtime.synchronize()
                    begin = perf_counter()
                    predict(arm)
                    ms.runtime.synchronize()
                    if repeat >= 2:
                        timings[arm].append((perf_counter() - begin) * 1000)
            row["times_ms"] = timings
            row["median_ms"] = {arm: median(values) for arm, values in timings.items()}
        record["rows"][stem] = row
        save_record(args.output, record)
        print(stem, scores, flush=True)

    record["means"] = {arm: np.mean([row["scores"][arm] for row in record["rows"].values()], axis=0).tolist()
                       for arm in ARMS}
    save_record(args.output, record)
    print("BENCHMARK_COMPLETE", args.dataset, digest(args.output), flush=True)


if __name__ == "__main__":
    main()
