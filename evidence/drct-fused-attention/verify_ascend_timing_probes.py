"""Recompute the cache and small-crop decisions from Ascend probe archives."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

from PIL import Image

from verify_standard_drct_benchmark import digest


CACHE_ARMS = ("original", "fused_single", "cached_single", "fused_dual", "cached_dual")
SMALL_ARMS = ("original", "folded_explicit", "fused", "fused_fp16")
FULL_SHAPES = {"0811": [339, 510], "0891": [510, 417]}
SMALL_SHAPES = {
    "0811": ((69, 69), (120, 80), (128, 128), (144, 180)),
    "0891": ((69, 69), (80, 120), (128, 128), (144, 180)),
}
CONFIRM_SOURCES = {"0811": "0841", "0891": "0871"}
CONFIRM_ROUTES = {"69x69": "folded_explicit", "120x80": "folded_explicit", "144x180": "fused"}


def load_archive(directory, repo, source_name, completion, arms):
    path = directory / "result.json"
    record = json.loads(path.read_text())
    source = digest(repo / source_name)
    if record["device"] != "Ascend" or "910B4" not in (directory / "npu.txt").read_text():
        raise ValueError("Expected Ascend 910B4")
    if source != digest(directory / source_name) or record["source_sha256"] != source:
        raise ValueError("Unexpected program version")
    if f"{completion} {digest(path)}" not in (directory / "run.log").read_text().splitlines():
        raise ValueError("No matching completion marker")
    parameters = dict.fromkeys(arms, 23565039)
    parameters["original"] = 27580719
    if record["parameters"] != parameters:
        raise ValueError("Unexpected parameter counts")
    return record


def timing(row, arms):
    samples = row["times_ms"]
    if set(samples) != set(arms) or any(
        len(values) != 6 or any(not isfinite(t) or t <= 0 for t in values) for values in samples.values()
    ):
        raise ValueError("Each variant must have six valid timings")
    medians = {arm: median(samples[arm]) for arm in arms}
    if medians != row["median_ms"]:
        raise ValueError("Timing summary does not match the individual measurements")
    return medians


def verify_cached_bias(directory, repo):
    record = load_archive(directory, repo, "probe_drct_cached_bias.py", "CACHED_BIAS_COMPLETE", CACHE_ARMS)
    if set(record["rows"]) != set(FULL_SHAPES) or record["cache_bytes"] != 33 * 2**20:
        raise ValueError("Unexpected image coverage or cache size")
    if not isfinite(record["cache_setup_ms"]) or record["cache_setup_ms"] <= 0:
        raise ValueError("Invalid cache initialization time")
    rows = {}
    for key, row in record["rows"].items():
        if row["lr_hw"] != FULL_SHAPES[key] or row["uint8_output_equal"] != {"single": True, "dual": True}:
            raise ValueError(f"{key}: unexpected shape or differing cached outputs")
        medians = timing(row, CACHE_ARMS)
        rows[key] = {"median_ms": medians,
                     "cached_single_change_pct_vs_fused_single": 100 * (medians["cached_single"] / medians["fused_single"] - 1),
                     "cached_dual_change_pct_vs_fused_dual": 100 * (medians["cached_dual"] / medians["fused_dual"] - 1),
                     "cached_dual_change_pct_vs_original": 100 * (medians["cached_dual"] / medians["original"] - 1)}
    return {"cache_bytes": record["cache_bytes"], "cache_setup_ms": record["cache_setup_ms"],
            "rows": rows, "single_passes": all(r["cached_single_change_pct_vs_fused_single"] <= -5 for r in rows.values()),
            "dual_passes": all(r["cached_dual_change_pct_vs_original"] < 0 for r in rows.values())}


def verify_small_shapes(directory, repo, data, confirmation=False):
    record = load_archive(directory, repo, "probe_drct_small_shapes.py", "DRCT_SMALL_SHAPES_COMPLETE", SMALL_ARMS)
    fold = json.loads((repo / "results/drct_projection_fold_cpu.json").read_text())
    tail = json.loads((repo / "results/drct_upsample_fold_probe_cpu.json").read_text())
    if record["artifacts"] != {"drct-l-ema.ckpt": fold["original_sha256"],
                               "teacher-folded.ckpt": fold["folded_sha256"],
                               "upsample-interior.npz": tail["coefficients_sha256"]}:
        raise ValueError("Unexpected weights or reconstruction kernel")
    orders = tuple(SMALL_ARMS[i:] + SMALL_ARMS[:i] for i in range(len(SMALL_ARMS)))
    orders += (orders[0][::-1], orders[2][::-1])
    if record["timed_orders"] != [list(order) for order in orders]:
        raise ValueError("Timing order changed")
    shape_plan = SMALL_SHAPES
    if confirmation:
        wrapper = "probe_drct_small_shape_confirmation.py"
        if digest(directory / wrapper) != digest(Path(__file__).with_name(wrapper)):
            raise ValueError("Unexpected confirmation entry point")
        shape_plan = {CONFIRM_SOURCES[source]: shapes for source, shapes in SMALL_SHAPES.items()}
    rows = {}
    for source, shapes in shape_plan.items():
        with (Image.open(data / f"DIV2K_valid_LR_bicubic/X4/{source}x4.png") as low_file,
              Image.open(data / f"DIV2K_valid_HR/{source}.png") as high_file):
            low, high = low_file.convert("RGB"), high_file.convert("RGB")
        for height, width in shapes:
            key = f"{source}-{height}x{width}"
            row = record["rows"][key]
            left, top = (low.width - width) // 2, (low.height - height) // 2
            crop = (left, top, left + width, top + height)
            padded = [size + (-size) % 16 for size in (height, width)]
            if (row["lr_hw"] != [height, width] or row["padded_lr_hw"] != padded
                    or row["lr_sha256"] != sha256(low.crop(crop).tobytes()).hexdigest()
                    or row["hr_sha256"] != sha256(high.crop(tuple(4 * side for side in crop)).tobytes()).hexdigest()):
                raise ValueError(f"{key}: crop geometry or source image differs")
            medians = timing(row, SMALL_ARMS)
            scores = row["scores"]
            if set(scores) != set(SMALL_ARMS) or any(len(v) != 2 or not all(map(isfinite, v)) for v in scores.values()):
                raise ValueError(f"{key}: invalid quality metrics")
            rows[key] = {arm: {"median_ms": medians[arm],
                               "latency_change_pct": 100 * (medians[arm] / medians["original"] - 1),
                               "psnr_delta_db": scores[arm][0] - scores["original"][0],
                               "ssim_delta": scores[arm][1] - scores["original"][1]} for arm in SMALL_ARMS}
    if set(rows) != set(record["rows"]):
        raise ValueError("Unexpected extra crop")
    levels = {}
    left_source, right_source = shape_plan
    for left_shape, right_shape in zip(shape_plan[left_source], shape_plan[right_source]):
        first = rows[f"{left_source}-{left_shape[0]}x{left_shape[1]}"]
        second = rows[f"{right_source}-{right_shape[0]}x{right_shape[1]}"]
        levels[f"{left_shape[0]}x{left_shape[1]}"] = [arm for arm in SMALL_ARMS[1:] if all(
            row[arm]["latency_change_pct"] <= -5 and abs(row[arm]["psnr_delta_db"]) <= 0.002
            and row[arm]["ssim_delta"] >= -0.0001 for row in (first, second)
        )]
    summary = {"rows": rows, "passing_arms_by_lr_size": levels}
    if confirmation:
        summary["confirmed_routes"] = {size: arm for size, arm in CONFIRM_ROUTES.items() if arm in levels[size]}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--div2k", type=Path, help="verify small shapes using this DIV2K directory")
    parser.add_argument("--confirmation", action="store_true", help="verify the two separate development sources")
    args = parser.parse_args()
    if args.confirmation and args.div2k is None:
        parser.error("--confirmation requires --div2k")
    if args.div2k is None:
        report = verify_cached_bias(args.directory, args.repo)
    else:
        report = verify_small_shapes(args.directory, args.repo, args.div2k, args.confirmation)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
