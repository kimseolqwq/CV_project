"""Measure the PSNR ceiling of a bounded cross-scale RGB correction on Ascend."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image
import scipy
from scipy.spatial import cKDTree

from evaluate_set14 import metrics


LUMA = np.array([65.481, 128.553, 24.966], dtype=np.float64) / 255
TILE = 4
HALO = 1
CANDIDATES = 4
SEARCH_COUNT = 16
MIN_LUMA_STD = 4
MAX_LUMA_RMSE = 4
WEIGHTS = (0.25, 0.5, 1.0)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def grid(shape, stride):
    rows, cols = np.meshgrid(*(np.arange(HALO, size - HALO - TILE + 1, stride)
                               for size in shape), indexing="ij")
    return np.column_stack((rows.ravel(), cols.ravel()))


def patches(array, origins, size):
    offset = np.arange(size)
    return array[origins[:, 0, None, None] + offset[None, :, None],
                 origins[:, 1, None, None] + offset[None, None, :]]


def descriptors(luma, origins):
    width = TILE + 2 * HALO
    values = patches(luma, origins - HALO, width).reshape(-1, width**2)
    return values - values.mean(axis=1, keepdims=True)


def nearest(query, query_origins, candidates, candidate_origins, same_scale):
    tree = cKDTree(candidates)
    distance, index = tree.query(query, k=SEARCH_COUNT, eps=0.2, workers=4)
    valid = (distance <= MAX_LUMA_RMSE * np.sqrt(query.shape[1]))
    valid &= query.std(axis=1)[:, None] >= MIN_LUMA_STD
    index = np.minimum(index, len(candidates) - 1)
    if same_scale:
        delta = candidate_origins[index] - query_origins[:, None, :]
        valid &= np.max(abs(delta), axis=2) >= 2 * TILE
    ordering = np.argsort(~valid, axis=1, kind="stable")[:, :CANDIDATES]
    return candidate_origins[np.take_along_axis(index, ordering, axis=1)], np.take_along_axis(valid, ordering, axis=1)


def resize_luma(image, shape):
    return np.asarray(Image.fromarray(image.astype(np.float32)).resize(shape[::-1], Image.Resampling.BICUBIC))


def phase_detail(luma):
    phase = luma.reshape(-1, TILE, 4, TILE, 4)
    return (phase - phase.mean(axis=(2, 4), keepdims=True)).reshape(luma.shape)


def quantize(pixels):
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


def assemble(base, origins, tiles):
    result = base.copy()
    offset = np.arange(4 * TILE)
    result[origins[:, 0, None, None] + offset[None, :, None],
           origins[:, 1, None, None] + offset[None, None, :]] = tiles
    return result


def correction_scores(query_origins, base_float, base, target, source, locations, valid):
    side = 4 * TILE
    pixels = patches(base_float, query_origins, side)
    zero = patches(base, query_origins, side)
    target_y = patches(target, query_origins, side) @ LUMA
    base_detail = phase_detail(pixels @ LUMA)
    best, fixed = zero.copy(), zero.copy()
    best_error = np.sum((zero @ LUMA - target_y)**2, axis=(1, 2))
    accepted = np.zeros(len(query_origins), dtype=bool)
    for rank in range(CANDIDATES):
        rows = np.flatnonzero(valid[:, rank])
        donor = phase_detail(patches(source, locations[rows, rank], side))
        correction = (donor - base_detail[rows]) / LUMA.sum()
        for weight in WEIGHTS:
            trial = quantize(pixels[rows] + weight * correction[..., None])
            if rank == 0 and weight == WEIGHTS[0]:
                fixed[rows] = trial
            error = np.sum((trial @ LUMA - target_y[rows])**2, axis=(1, 2))
            better = error < best_error[rows]
            chosen = rows[better]
            best[chosen], best_error[chosen] = trial[better], error[better]
            accepted[chosen] = True

    reference = Image.fromarray(target)
    return {"lr_only": list(map(float, metrics(reference, Image.fromarray(assemble(base, query_origins, fixed))))),
            "oracle": list(map(float, metrics(reference, Image.fromarray(assemble(base, query_origins, best))))),
            "match_coverage": float(valid.any(axis=1).mean()),
            "oracle_coverage": float(accepted.mean()),
            "query_tiles": len(query_origins)}


def measure_image(low, target, prediction):
    luma = low @ LUMA
    even = tuple((size // 2) * 2 for size in luma.shape)
    pyramid = resize_luma(luma[:even[0], :even[1]], (even[0] // 2, even[1] // 2))
    source_2x = resize_luma(luma, (2 * luma.shape[0], 2 * luma.shape[1]))
    queries = grid(luma.shape, TILE)
    query = descriptors(luma, queries)
    base_float = np.clip(prediction, 0, 1) * 255
    base = quantize(base_float)
    result = {"zero": list(map(float, metrics(Image.fromarray(target), Image.fromarray(base))))}
    for name, candidates, source in (("same_scale", luma, base_float @ LUMA),
                                     ("cross_scale", pyramid, source_2x)):
        sites = grid(candidates.shape, 2)
        locations, valid = nearest(query, queries, descriptors(candidates, sites), sites, name == "same_scale")
        result[name] = correction_scores(4 * queries, base_float, base, target, source, 4 * locations, valid)
        if result[name]["oracle"][0] + 1e-10 < result["zero"][0]:
            raise ValueError("The zero-inclusive, non-overlapping oracle reduced PSNR")
    return result


def input_paths(protocol, roots):
    pairs = {}
    for key, hashes in protocol["pairs"].items():
        paths = []
        for kind in ("DIV2K_valid_LR_bicubic/X4", "DIV2K_valid_HR"):
            name = next(name for name in hashes if name.startswith(kind + "/"))
            path = next((root / name for root in roots if (root / name).is_file()
                         and digest(root / name) == hashes[name]), None)
            if path is None:
                raise ValueError(f"Missing or unverified data file {name}")
            paths.append(path)
        pairs[key] = paths
    return pairs


def summary(rows):
    report = {}
    for name in ("same_scale", "cross_scale"):
        for mode in ("lr_only", "oracle"):
            delta = [row[name][mode][0] - row["zero"][0] for row in rows.values()]
            report[f"{name}_{mode}"] = {
                "psnr_y_delta_db": mean(delta),
                "ssim_y_delta": mean(row[name][mode][1] - row["zero"][1] for row in rows.values()),
                "wins": sum(change > 1e-10 for change in delta),
                "without_best_db": mean(sorted(delta)[:-1]),
                "match_coverage": mean(row[name]["match_coverage"] for row in rows.values()),
                "oracle_coverage": mean(row[name]["oracle_coverage"] for row in rows.values()),
            }
    cross = report["cross_scale_oracle"]
    same = report["same_scale_oracle"]
    report["screen_passes"] = (cross["psnr_y_delta_db"] >= 0.02 and cross["without_best_db"] >= 0.01
                                and cross["wins"] >= 8 and cross["ssim_y_delta"] >= 0
                                and cross["psnr_y_delta_db"] - same["psnr_y_delta_db"] >= 0.005)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "protocol", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--data", required=True, action="append", type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    pairs = input_paths(protocol, args.data)
    if len(pairs) != 12 or pairs.keys() != protocol["baseline"].keys():
        raise ValueError("Unexpected validation split")
    if any(digest(args.prior / name) != checksum for name, checksum in protocol["assets"].items()):
        raise ValueError("Unexpected folded DRCT-L backbone")
    if args.check_inputs:
        print(json.dumps({"validated_image_ids": list(pairs)}))
        return

    import mindspore as ms
    from drct_l import DRCTLarge, predict_drct_float
    from drct_polyphase_tail import install_polyphase_tail
    from pilot_drct_head import save_record
    from region_pilot import load_model
    from train_div2k import load_pair

    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE,
                   ascend_config={"precision_mode": "must_keep_origin_dtype", "conv_allow_hf32": False,
                                  "matmul_allow_hf32": False})
    model = load_model(DRCTLarge(fold_projections=True), args.prior / "teacher-folded.ckpt")
    model = install_polyphase_tail(model, args.prior / "kit/upsample-interior.npz")
    context = {"device": "Ascend", "mindspore": ms.__version__, "scipy": scipy.__version__,
               "protocol_sha256": digest(args.protocol), "source_sha256": digest(Path(__file__)),
               "parameters": sum(param.size for param in model.get_parameters())}
    record = json.loads(args.output.read_text()) if args.output.exists() else {"context": context, "rows": {}}
    if record["context"] != context or set(record["rows"]) - set(pairs):
        raise ValueError("Existing output has a different experiment context")
    for key, paths in pairs.items():
        if key in record["rows"]:
            continue
        low, high = load_pair(*paths)
        start = perf_counter()
        scores = measure_image(low, high, predict_drct_float(model, low))
        if not np.allclose(scores["zero"], protocol["baseline"][key], rtol=0, atol=1e-10):
            raise ValueError(f"Archived Ascend baseline differs for {key}: {scores['zero']}")
        scores["wall_seconds"] = perf_counter() - start
        record["rows"][key] = scores
        save_record(args.output, record)
        print("CROSS_SCALE_ROW", key, scores, flush=True)
    record["summary"] = summary(record["rows"])
    save_record(args.output, record)
    print("CROSS_SCALE_COMPLETE", digest(args.output), record["summary"], flush=True)


if __name__ == "__main__":
    main()
