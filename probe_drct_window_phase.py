"""Test single-pass window placement within the original DRCT-L compute budget."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, WINDOW, predict_drct, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import luminance, metrics
from probe_drct_fused_attention import FusedWindowAttention
from profile_drct_dataset_shapes import count
from region_pilot import digest, load_model
from train_div2k import load_pair


IDS = ("0804", "0816", "0828", "0840", "0852", "0876", "0888", "0900")
OFFSETS = (0, 4, 8, 12)
PADDING_MAC_PER_PIXEL = 2 * 12 * WINDOW**2 * 92


def window_scores(rgb, per_pixel):
    height, width = rgb.shape[:2]
    y = luminance(Image.fromarray(rgb))
    dy = np.diff(y, axis=0)**2
    dx = np.diff(y, axis=1)**2

    # In each dense group, three blocks use normal windows and two are shifted.
    def seams(energy, axis, pad):
        starts = np.arange(1, energy.shape[axis] + 1)
        phases = (starts + pad) % WINDOW
        normal = np.take(energy, np.flatnonzero(phases == 0), axis=axis)
        shifted = np.take(energy, np.flatnonzero(phases == WINDOW // 2), axis=axis)
        return 3 * float(normal.sum()) + 2 * float(shifted.sum())

    original = count(height, width, *per_pixel)["original_mac"]
    horizontal = {pad: seams(dx, 1, pad) for pad in OFFSETS}
    vertical = {pad: seams(dy, 0, pad) for pad in OFFSETS}
    seeds = {}
    for top in OFFSETS:
        for left in OFFSETS:
            info = count(height + top, width + left, *per_pixel)
            ph, pw = info["padded_hw"]
            mac = info["polyphase_mac"] + ph * pw * PADDING_MAC_PER_PIXEL
            if mac <= 0.98 * original or (top, left) == (0, 0):
                name = f"{top},{left}"
                seeds[name] = {"offset": [top, left], "padded_hw": [ph, pw],
                               "mac": mac, "original_mac": original,
                               "seam_energy": vertical[top] + horizontal[left]}
    return seeds


def infer_at_phase(model, rgb, choice, mask):
    h, w = rgb.shape[:2]
    top, left = choice["offset"]
    ph, pw = choice["padded_hw"]
    padded = np.pad(rgb, ((top, ph - h - top), (left, pw - w - left), (0, 0)), mode="reflect")
    nchw = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    output = model(ms.Tensor(nchw), mask)[0, :, 4*top:4*(top+h), 4*left:4*(left+w)]
    sr = output.asnumpy().transpose(1, 2, 0)
    if not np.isfinite(sr).all():
        raise ValueError("Nonfinite restoration")
    return Image.fromarray(np.rint(255 * np.clip(sr, 0, 1)).astype(np.uint8))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "prior", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    profile = json.loads((args.prior / "kit/drct_projection_fold_cpu.json").read_text())
    assert profile["mac_lr_hw"] == [64, 64]
    costs = tuple(profile[key]["total_mac"] // 64**2 for key in ("original_profile", "folded_profile"))
    pairs = {key: (args.data / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png",
                   args.data / f"DIV2K_valid_HR/{key}.png") for key in IDS}
    rows = {}
    for key, (lr, hr) in pairs.items():
        low, high = load_pair(lr, hr)
        candidates = window_scores(low, costs)
        selected = min(candidates, key=lambda name: (candidates[name]["seam_energy"], candidates[name]["mac"]))
        rows[key] = {"lr_hw": list(low.shape[:2]), "lr_sha256": sha256(low.tobytes()).hexdigest(),
                     "hr_sha256": sha256(high.tobytes()).hexdigest(), "candidate": selected,
                     "offsets": candidates}
    out = {"device": "Ascend" if not args.plan_only else None, "code_sha256": digest(Path(__file__)), "rows": rows}

    def save():
        pending = args.output.with_suffix(".tmp")
        pending.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        pending.replace(args.output)

    save()
    if args.plan_only:
        return
    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    kernel = args.prior / "kit/upsample-interior.npz"
    original = args.prior / "drct-l-ema.ckpt"
    folded = args.prior / "teacher-folded.ckpt"
    tail = json.loads((args.prior / "kit/drct_upsample_fold_probe_cpu.json").read_text())
    for path, expected in ((original, profile["original_sha256"]), (folded, profile["folded_sha256"]),
                           (kernel, tail["coefficients_sha256"])):
        if digest(path) != expected:
            raise ValueError(f"Unrecognized weight file: {path}")
    out["weights"] = {path.name: digest(path) for path in (original, folded, kernel)}
    raw = load_model(DRCTLarge(), original)
    model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded), kernel)
    for layer in model.layers:
        for block in layer.blocks:
            block.attn = FusedWindowAttention(block.attn)
    model.set_train(False)
    for key, row in rows.items():
        low, high = load_pair(*pairs[key])
        reference = Image.fromarray(high)
        row["original"] = list(map(float, metrics(reference, predict_drct(raw, low))))
        mask = {}
        for opt in row["offsets"].values():
            shape = tuple(opt["padded_hw"])
            if shape not in mask:
                mask[shape] = ms.Tensor(shifted_mask(*shape)[:, None] < 0)
            restored = infer_at_phase(model, low, opt, mask[shape])
            opt["score"] = list(map(float, metrics(reference, restored)))
        row["oracle"] = max(row["offsets"], key=lambda name: row["offsets"][name]["score"][0])
        row["random_expected"] = np.mean([v["score"] for v in row["offsets"].values()], axis=0).tolist()
        print(key, row["candidate"], row["oracle"], flush=True)
        save()
    def effects(row):
        offsets = row["offsets"]
        return {name: offsets[offset]["score"] for name, offset in
                (("zero", "0,0"), ("seams", row["candidate"]), ("oracle", row["oracle"]))}
    out["means"] = {key: np.mean([effects(row)[key] for row in rows.values()], axis=0).tolist()
                    for key in ("zero", "seams", "oracle")}
    out["means"]["original"] = np.mean([row["original"] for row in rows.values()], axis=0).tolist()
    out["means"]["random_expected"] = np.mean([row["random_expected"] for row in rows.values()], axis=0).tolist()
    out["fixed_phase_means"] = {
        name: np.mean([row["offsets"].get(name, row["offsets"]["0,0"])["score"]
                       for row in rows.values()], axis=0).tolist()
        for name in (f"{top},{left}" for top in OFFSETS for left in OFFSETS)
    }
    save()
    print("WINDOW_PHASE_COMPLETE", digest(args.output), out["means"], flush=True)


if __name__ == "__main__":
    main()
