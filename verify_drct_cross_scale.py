"""Recompute the preregistered screen from an exported Ascend result bundle."""

import argparse
import hashlib
import json
import math
import re
import tarfile
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
PAYLOADS = {"result.json", "inputs.json", "npu.txt", "run.log"}
ARMS = ("same_scale", "cross_scale")
MODES = ("lr_only", "oracle")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def unpack(path):
    with tarfile.open(path, "r:gz") as archive:
        files = archive.getmembers()
        expected = PAYLOADS | {"SHA256SUMS"}
        require(len(files) == len(expected) and {member.name for member in files} == expected,
                "Unexpected archive members")
        require(all(member.isfile() for member in files), "Archive members must be regular files")
        contents = {member.name: archive.extractfile(member).read() for member in files}
    manifest = [line.split() for line in contents["SHA256SUMS"].decode().splitlines()]
    require(len(manifest) == len(PAYLOADS) and all(len(entry) == 2 for entry in manifest),
            "Malformed checksum manifest")
    require({name for _, name in manifest} == PAYLOADS, "Unexpected checksum entries")
    for digest, name in manifest:
        require(sha256(contents[name]) == digest, f"Checksum mismatch for {name}")
    return contents


def validate_score(score, label):
    require(isinstance(score, list) and len(score) == 2, f"Invalid score pair for {label}")
    psnr, ssim = score
    require(all(type(value) in (int, float) and math.isfinite(value) for value in score)
            and psnr >= 0 and -1 <= ssim <= 1, f"Invalid metric value for {label}")


def recompute(rows):
    report = {}
    for arm in ARMS:
        for mode in MODES:
            delta = [row[arm][mode][0] - row["zero"][0] for row in rows.values()]
            report[f"{arm}_{mode}"] = {
                "psnr_y_delta_db": mean(delta),
                "ssim_y_delta": mean(row[arm][mode][1] - row["zero"][1] for row in rows.values()),
                "wins": sum(value > 1e-10 for value in delta),
                "without_best_db": mean(sorted(delta)[:-1]),
                "match_coverage": mean(row[arm]["match_coverage"] for row in rows.values()),
                "oracle_coverage": mean(row[arm]["oracle_coverage"] for row in rows.values()),
            }
    cross = report["cross_scale_oracle"]
    same = report["same_scale_oracle"]
    report["screen_passes"] = (cross["psnr_y_delta_db"] >= 0.02 and cross["without_best_db"] >= 0.01
                               and cross["wins"] >= 8 and cross["ssim_y_delta"] >= 0
                               and cross["psnr_y_delta_db"] - same["psnr_y_delta_db"] >= 0.005)
    return report


def verify(path, expected_sha256):
    if expected_sha256 is not None:
        require(sha256(path.read_bytes()) == expected_sha256.lower(), "Archive checksum mismatch")
    contents = unpack(path)
    protocol_bytes = (ROOT / "results/drct-cross-scale-protocol.json").read_bytes()
    probe_bytes = (ROOT / "probe_drct_cross_scale.py").read_bytes()
    protocol = json.loads(protocol_bytes)
    baseline = protocol["baseline"]
    result = json.loads(contents["result.json"])
    context = result["context"]
    require(context["protocol_sha256"] == sha256(protocol_bytes)
            and context["source_sha256"] == sha256(probe_bytes), "Unexpected protocol or probe revision")
    require(context["device"] == "Ascend" and context["parameters"] == 23_565_039
            and b"910B4" in contents["npu.txt"], "Unexpected hardware or model")
    completion = re.findall(rb"^CROSS_SCALE_COMPLETE ([0-9a-f]{64}) ", contents["run.log"], re.M)
    require(completion and completion[-1].decode() == sha256(contents["result.json"]),
            "Run log does not attest the final result")
    rows = result["rows"]
    validated = json.loads(contents["inputs.json"])["validated_image_ids"]
    require(len(rows) == len(validated) == 12 and set(rows) == set(validated) == set(baseline),
            "Incomplete or unexpected validation split")
    for image_id, row in rows.items():
        zero = row["zero"]
        validate_score(zero, image_id)
        require(all(abs(a - b) <= 1e-10 for a, b in zip(zero, baseline[image_id])),
                f"Zero-step reference mismatch for {image_id}")
        require(math.isfinite(row["wall_seconds"]) and row["wall_seconds"] > 0,
                f"Invalid elapsed time for {image_id}")
        for arm in ARMS:
            scores = row[arm]
            label = f"{image_id} {arm}"
            for mode in MODES:
                validate_score(scores[mode], f"{label} {mode}")
            require(scores["oracle"][0] + 1e-10 >= zero[0], f"Invalid oracle for {label}")
            require(0 <= scores["oracle_coverage"] <= scores["match_coverage"] <= 1
                    and type(scores["query_tiles"]) is int and scores["query_tiles"] > 0,
                    f"Invalid coverage for {label}")
    actual = recompute(rows)
    saved = result["summary"]
    require(set(saved) == set(actual), "Unexpected summary fields")
    require(saved["screen_passes"] is actual["screen_passes"], "Screen decision mismatch")
    for name in set(actual) - {"screen_passes"}:
        require(set(saved[name]) == set(actual[name]), f"Unexpected summary fields for {name}")
        for metric, expected in actual[name].items():
            value = saved[name][metric]
            require(type(value) in (int, float) and math.isclose(value, expected, rel_tol=0, abs_tol=1e-12),
                    f"Summary mismatch for {name} {metric}")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", help="Archive checksum printed by the Ascend runner")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.archive, args.sha256), indent=2, sort_keys=True))
    except (KeyError, OSError, ValueError, TypeError, tarfile.TarError) as error:
        parser.exit(1, f"Invalid result bundle: {error}\n")


if __name__ == "__main__":
    main()
