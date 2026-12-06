"""Compare the frozen HAT-L teacher with DRCT-L on matched DIV2K whole images."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image

from prepare_hat_l_whole_probe import CALIBRATION_SHA, IDS, PUBLIC_WEIGHTS_SHA, digest, image_paths


def find_pairs(protocol, roots):
    pairs, missing = {}, []
    for image_id in IDS:
        paths = []
        for relative in image_paths(image_id):
            candidates = (root / relative for root in roots)
            expected = protocol["div2k_pairs"][image_id][relative]
            found = next((path for path in candidates if path.is_file() and digest(path) == expected), None)
            if found is None:
                missing.append(relative)
            paths.append(found)
        pairs[image_id] = paths
    return pairs, missing


def rgb8(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def predict_hat(model, low):
    import mindspore as ms

    from drct_l import reflect_pad_rgb
    from hat_l_mindspore import prepare_hat_geometry

    height, width = low.shape[:2]
    padded = reflect_pad_rgb(low)
    mask, indices = prepare_hat_geometry(*padded.shape[:2])
    features = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    output = model(ms.Tensor(features), mask, indices).asnumpy()[0, :, :4*height, :4*width].transpose(1, 2, 0)
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite HAT-L output")
    return output


def score_pair(target, prediction):
    from evaluate_set14 import metrics

    return list(map(float, metrics(Image.fromarray(target), Image.fromarray(rgb8(prediction)))))


def decision(rows):
    d_psnr = [row["whole"]["hat_l"][0] - row["whole"]["drct_l"][0] for row in rows.values()]
    d_ssim = [row["whole"]["hat_l"][1] - row["whole"]["drct_l"][1] for row in rows.values()]
    tail_trim = mean(sorted(d_psnr)[:-1])
    gain, ssim, wins = mean(d_psnr), mean(d_ssim), sum(value > 0 for value in d_psnr)
    return {"psnr_gain_db": gain, "ssim_gain": ssim, "psnr_wins": wins,
            "psnr_gain_without_largest_db": tail_trim,
            "screen_passes": gain >= 0.05 and wins >= 6 and ssim >= 0 and tail_trim >= 0.03}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "kit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--data", action="append", type=Path, default=[])
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args()
    manifest = args.kit / "protocol.json"
    protocol = json.loads(manifest.read_text())
    if protocol["official_ema_sha256"] != PUBLIC_WEIGHTS_SHA or set(protocol["div2k_pairs"]) != set(IDS):
        raise ValueError("Unexpected teacher or development manifest")
    pairs, missing = find_pairs(protocol, args.data)
    if args.check_inputs:
        print(json.dumps({"found": {key: [str(path) if path else None for path in paths]
                                    for key, paths in pairs.items()}, "missing": missing}, indent=2))
        return
    if missing and not args.parity_only:
        parser.error(f"Missing manifest-matched images: {missing}")
    if args.output.exists() and args.parity_only:
        parser.error("use a separate output file for the calibration")

    import mindspore as ms

    from drct_l import DRCTLarge, predict_drct_float
    from hat_l_mindspore import HATLarge
    from pilot_drct_head import save_record
    from region_pilot import load_model
    from train_div2k import load_pair

    ema = args.kit / "hat-l-ema.npz"
    raw = args.prior / "drct-l-ema.ckpt"
    original_sha = json.loads((args.prior / "kit/drct_projection_fold_cpu.json").read_text())["original_sha256"]
    if digest(ema) != protocol["converted_ema_sha256"] or digest(raw) != original_sha:
        raise ValueError("Unexpected source weights")
    padcheck = args.kit / "calibration-hat.npy"
    calibration_low = np.load(args.kit / "calibration-lr.npy", allow_pickle=False)
    if (digest(padcheck) != CALIBRATION_SHA
            or sha256(calibration_low.tobytes()).hexdigest() != protocol["calibration_lr_pixel_sha256"]):
        raise ValueError("Calibration artifacts differ")
    expected = np.load(padcheck, allow_pickle=False)

    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE, ascend_config={"precision_mode": "must_keep_origin_dtype", "conv_allow_hf32": False, "matmul_allow_hf32": False})
    with np.load(ema, allow_pickle=False) as archive:
        hat = HATLarge(archive)
    hat.set_train(False)
    actual = predict_hat(hat, calibration_low)
    if expected.shape != actual.shape:
        raise ValueError("Unexpected calibration shape")
    delta = actual - expected
    parity = {"float_max_abs": float(np.abs(delta).max()), "float_rmse": float(np.sqrt(np.mean(delta**2))),
              "uint8_max_abs": int(np.abs(rgb8(actual).astype(np.int16) - rgb8(expected)).max())}
    print("HAT_L_CALIBRATION", parity, flush=True)
    if parity["float_max_abs"] > 2e-4 or parity["float_rmse"] > 2e-5 or parity["uint8_max_abs"] > 1:
        raise ValueError("Existing PyTorch predictions do not validate the Ascend inference path")
    fingerprint = {"device": "Ascend", "mindspore": ms.__version__, "protocol_sha256": digest(manifest),
                   "source_sha256": digest(Path(__file__)), "drct_ema_sha256": original_sha,
                   "architecture_sha256": digest(Path(__file__).with_name("hat_l_mindspore.py"))}
    record = {"provenance": fingerprint, "calibration": parity, "rows": {}}
    if args.parity_only:
        save_record(args.output, record)
        return
    if args.output.exists():
        record = json.loads(args.output.read_text())
        if record["provenance"] != fingerprint:
            raise ValueError("Existing result belongs to another run")
    drct = load_model(DRCTLarge(), raw)
    drct.set_train(False)
    for image_id, paths in pairs.items():
        if image_id in record["rows"]:
            continue
        low, high = load_pair(*paths)
        row = {"lr_hw": list(low.shape[:2]), "whole": {}, "matched_center_from_whole": {},
               "matched_center_from_crop": {}, "whole_single_call_seconds": {}}
        y, x = (16 * ((size - 128) // 32) for size in low.shape[:2])
        crop = low[y:y+128, x:x+128]
        inner_y, inner_x = 4*y+128, 4*x+128
        central_region = np.s_[inner_y:inner_y+256, inner_x:inner_x+256]
        for name, predict in (("drct_l", lambda image: predict_drct_float(drct, image)),
                              ("hat_l", lambda image: predict_hat(hat, image))):
            ms.runtime.synchronize()
            start = perf_counter()
            whole = predict(low)
            ms.runtime.synchronize()
            row["whole_single_call_seconds"][name] = perf_counter() - start
            row["whole"][name] = score_pair(high, whole)
            row["matched_center_from_whole"][name] = score_pair(high[central_region], whole[central_region])
            row["matched_center_from_crop"][name] = score_pair(high[central_region], predict(crop)[128:384, 128:384])
        record["rows"][image_id] = row
        save_record(args.output, record)
        print(image_id, row, flush=True)
    record["decision"] = decision(record["rows"])
    save_record(args.output, record)
    print("HAT_L_WHOLE_COMPLETE", digest(args.output), record["decision"], flush=True)


if __name__ == "__main__":
    main()
