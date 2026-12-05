"""Measure FP32-input x4 inference at batch one and compare a fixed probe across devices."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import mindspore as ms
import numpy as np

from sr_model import MODELS


def synchronize(output, device):
    if device == "Ascend":
        ms.runtime.synchronize()
    else:
        output.asnumpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, choices=[*MODELS, "drct-l", "rlfn-ntire"])
    parser.add_argument("--device", required=True, choices=["Ascend", "CPU"])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--write-reference", type=Path, help="save CPU probe array for the Ascend run")
    refs.add_argument("--reference", type=Path, help="compare output against a saved probe array")
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1:
        parser.error("Warmup and repeat counts must be positive")
    if args.output.exists() or (args.write_reference and args.write_reference.exists()):
        parser.error("An output already exists")
    if args.write_reference and args.device != "CPU":
        parser.error("--write-reference requires CPU")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    probe = np.random.default_rng(13).random((1, 3, 64, 64), dtype=np.float32)
    inputs = (ms.Tensor(probe),)
    if args.model == "drct-l":
        from drct_l import DRCTLarge, shifted_mask
        model = DRCTLarge()
        inputs += (ms.Tensor(shifted_mask(64, 64)),)
    elif args.model == "rlfn-ntire":
        from rlfn_ntire import RLFNNTIRE
        model = RLFNNTIRE()
    else:
        model = MODELS[args.model]()
    state = ms.load_checkpoint(str(args.checkpoint))
    missing, extra = ms.load_param_into_net(model, state, strict_load=True)
    if missing or extra:
        raise ValueError(f"Checkpoint mismatch: {missing}, {extra}")
    model.set_train(False)
    for _ in range(args.warmup):
        output = model(*inputs)
        synchronize(output, args.device)
    times = []
    for _ in range(args.repeats):
        start = perf_counter_ns()
        output = model(*inputs)
        synchronize(output, args.device)
        times.append((perf_counter_ns() - start) / 1e6)
    array = output.asnumpy()
    if array.shape != (1, 3, 256, 256) or not np.isfinite(array).all():
        raise ValueError("Invalid x4 probe output")
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    record = {"model": args.model, "checkpoint_sha256": digest, "device": args.device,
              "mindspore": ms.__version__, "machine": platform.machine(), "mode": "PYNATIVE",
              "input_shape": list(probe.shape), "input_dtype": str(probe.dtype),
              "probe_sha256": hashlib.sha256(probe.tobytes()).hexdigest(),
              "parameters": sum(p.size for p in model.trainable_params()), "warmup": args.warmup,
              "repeats": args.repeats, "timing_boundary": "device synchronize" if args.device == "Ascend" else "host readback",
              "latencies_ms": times, "median_ms": float(np.median(times)),
              "p95_ms": float(np.percentile(times, 95))}
    if args.reference:
        baseline = np.load(args.reference, allow_pickle=False)
        if baseline.shape != array.shape or not np.isfinite(baseline).all():
            raise ValueError("Invalid reference array")
        diff = np.abs(array.astype(np.float64) - baseline)
        record["cpu_reference_error"] = {"mean_abs": float(diff.mean()), "max_abs": float(diff.max()),
                                         "p99_abs": float(np.percentile(diff, 99))}
    if args.write_reference:
        with args.write_reference.open("xb") as f:
            np.save(f, array, allow_pickle=False)
    with args.output.open("x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(f"{args.model} on {args.device}: median {record['median_ms']:.2f} ms, p95 {record['p95_ms']:.2f} ms")


if __name__ == "__main__":
    main()
