"""Build a portable supplement to ascend-sr-benchmark.tar.gz using only fixed LR crops."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from region_pilot import VALID, center, digest
from train_div2k import pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "rlfn", "compact_result", "rlfn_result", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output tar.gz")
    repo = Path(__file__).resolve().parent
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp)/"ascend-region-benchmark"
        stage.mkdir()
        for name in ["run_region_benchmark.sh", "benchmark_region.py", "region_pilot.py", "score_region_pilot.py",
                     "train_div2k.py", "sr_model.py", "sr_loss.py", "rlfn_ntire.py", "drct_l.py", "evaluate_set14.py"]:
            shutil.copy2(repo/name, stage/name)
        shutil.copytree(repo/"third_party", stage/"third_party")
        (stage/"weights").mkdir()
        shutil.copy2(args.rlfn, stage/"weights/rlfn-ntire.ckpt")
        for name, path in [("compact", args.compact_result), ("rlfn", args.rlfn_result)]:
            result = json.loads(path.read_text())
            if result["config"].get("fast_model", "compact") != name or result["validation_ids"] != list(VALID):
                raise ValueError("Unexpected pilot result file")
            if name == "rlfn" and result["config"]["rlfn_sha256"] != digest(args.rlfn):
                raise ValueError("RLFN weights differ from the reference")
            payload = {key: result[key] for key in ["config", "selector"]}
            (stage/f"{name}-policy.json").write_text(json.dumps(payload, indent=2)+"\n")
        inputs = {int(hr.stem): (lr, hr) for lr, hr in pairs(args.data, "valid")}
        (stage/"crops").mkdir()
        for idx in VALID:
            lr, _ = center(*inputs[idx])
            lr.save(stage/f"crops/{idx:04}.png")
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        (stage/"SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(stage)}\n" for p in files))
        archive = Path(temp)/"bundle.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(stage, arcname=stage.name)
        archive.rename(args.output)
    print(args.output, args.output.stat().st_size, digest(args.output))


if __name__ == "__main__":
    main()
