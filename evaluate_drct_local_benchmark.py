"""Evaluate the frozen texture-selected extra view on standard benchmark image pairs."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct, predict_drct_float, reflect_pad_rgb
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_local_view import rectangles, blend_view
from region_pilot import digest, load_model


def quantize(rgb):
    return Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "raw", "folded", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--ids", type=int, nargs="+", required=True)
    p.add_argument("--saved-raw", type=Path, help="existing complete SR PNGs from the raw checkpoint")
    p.add_argument("--saved-folded", type=Path, help="existing complete SR PNGs from the folded checkpoint")
    a = p.parse_args()
    if a.output.exists() or len(set(a.ids)) != len(a.ids):
        p.error("use a new output and distinct image indices")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    raw = None if a.saved_raw else load_model(DRCTLarge(), a.raw)
    folded = load_model(DRCTLarge(fold_projections=True), a.folded)
    record = {"device": "CPU", "mindspore": ms.__version__, "dataset": a.pairs.parent.name,
              "ids": a.ids, "original_sha256": digest(a.raw), "folded_sha256": digest(a.folded),
              "halo_lr": 16, "extra_area_cap": 0.12, "rows": {}}
    for i in a.ids:
        stem = f"img_{i:03}_SRF_4"
        with Image.open(a.pairs / f"{stem}_LR.png") as img:
            low = np.asarray(img.convert("RGB"))
        with Image.open(a.pairs / f"{stem}_HR.png") as img:
            high = img.convert("RGB")
        h, w = low.shape[:2]
        if high.size != (4*w, 4*h):
            raise ValueError(f"dimension mismatch for {stem}")
        if a.saved_raw:
            with Image.open(a.saved_raw / f"{stem}_SR.png") as img:
                original = img.convert("RGB")
        else:
            original = predict_drct(raw, low)
        pad = reflect_pad_rgb(low)
        selection = rectangles(pad)
        row = {"lr_hw": [h, w], "used_extra_view": selection is not None}
        if a.saved_folded and selection is None:
            with Image.open(a.saved_folded / f"{stem}_SR.png") as img:
                base = img.convert("RGB")
        else:
            sr = predict_drct_float(folded, pad)
            base = quantize(sr[:4*h, :4*w])
            if a.saved_folded:
                with Image.open(a.saved_folded / f"{stem}_SR.png") as img:
                    diff = np.abs(np.asarray(base, dtype=np.int16) - np.asarray(img.convert("RGB"), dtype=np.int16))
                    row["cache_max_uint8_error"] = int(diff.max())
                    row["cache_changed_channels"] = int(np.count_nonzero(diff))
                    if diff.max() > 1:
                        raise ValueError(f"cached output differs by more than one quantization level for {stem}")
        extra = base
        if selection is not None:
            shape, origins = selection
            extra = quantize(blend_view(folded, pad, sr, shape, origins["texture"])[:4*h, :4*w])
            row.update(shape=shape, origin=origins["texture"], extra_fraction=shape[0]*shape[1]/(pad.shape[0]*pad.shape[1]))
        row["scores"] = {k: list(metrics(high, im)) for k, im in
                         (("original", original), ("folded", base), ("texture", extra))}
        record["rows"][str(i)] = row
        save_record(a.output, record)
        print(stem, flush=True)
    record["mean"] = {arm: np.mean([r["scores"][arm] for r in record["rows"].values()], axis=0).tolist()
                      for arm in ("original", "folded", "texture")}
    save_record(a.output, record)


if __name__ == "__main__":
    main()
