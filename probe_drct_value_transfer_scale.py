"""Separate the learned teacher direction from the overall update magnitude on Ascend."""

import argparse
import json
from pathlib import Path
from statistics import mean

import mindspore as ms
import numpy as np

from prepare_hat_l_whole_probe import digest
from train_drct_hat_value_transfer import (
    ASSETS, backbone, load_pair, predict_drct_float, projections, save_record, score_pair, validation_inputs,
)


SOURCE_RESULT = "evidence/drct-hat-value-transfer/20261206/full/result.json"
COEFFICIENTS = {
    "zero": (0, 0), "hr": (1, 0), "hat": (1, 1), "hr_hat2": (1, 2), "hr_hat4": (1, 4),
    "hr_hat8": (1, 8), "hr_hat16": (1, 16), "hr8": (8, 0), "hat8": (8, 8),
}


def endpoints(archive, expected, full_weight):
    saved_values = {}
    for name, checksum in expected.items():
        file = archive / f"{name}-merged.npz"
        if digest(file) != checksum:
            raise ValueError(f"Endpoint checksum differs for {name}")
        with np.load(file, allow_pickle=False) as data:
            saved_values[name] = [data[f"value_{i}"] for i in range(len(full_weight))]
    bank = {}
    for name, (alpha, beta) in COEFFICIENTS.items():
        weights = []
        for weight, hr, hat in zip(full_weight, saved_values["hr"], saved_values["hat"]):
            split = 2 * weight.shape[1]
            zero = weight[split:]
            # Keep the calculation in double precision until the final FP32 weight write.
            value = zero.astype(np.float64) + alpha * (hr.astype(np.float64) - zero)
            value += beta * (hat.astype(np.float64) - hr)
            weights.append(ms.Tensor(np.concatenate((weight[:split], value.astype(np.float32)))))
        bank[name] = weights
    return bank


def summarize(rows):
    output = {}
    for name in COEFFICIENTS:
        zero = [row[name][0] - row["zero"][0] for row in rows.values()]
        hr = [row[name][0] - row["hr"][0] for row in rows.values()]
        ssim = mean(row[name][1] - row["zero"][1] for row in rows.values())
        wins = sum(x > 0 for x in zero)
        trimmed = mean(sorted(zero)[:-1])
        output[name] = {"psnr_vs_zero_db": mean(zero), "psnr_vs_hr_db": mean(hr), "ssim_vs_zero": ssim,
                        "psnr_wins": wins, "psnr_without_best_db": trimmed,
                        "diagnostic_gate": mean(zero) >= 0.02 and mean(hr) >= 0.01 and wins >= 8 and ssim >= 0 and trimmed >= 0.01}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "archive", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--data", action="append", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    protocol = repo / "results/div2k-value-transfer.json"
    ref = repo / SOURCE_RESULT
    reference = json.loads(ref.read_text())
    pairs, missing = validation_inputs(json.loads(protocol.read_text()), args.data)
    if (missing or digest(protocol) != reference["context"]["provenance"]["protocol"] or
            any(digest(args.prior / name) != checksum for name, checksum in ASSETS.items())):
        raise ValueError(f"Unexpected backbone, protocol or input files: {missing}")
    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE,
                   ascend_config={"precision_mode": "must_keep_origin_dtype", "conv_allow_hf32": False,
                                  "matmul_allow_hf32": False})
    model = backbone(args.prior)
    attention = projections(model)
    checkpoint_hashes = reference["context"]["endpoints"]
    bank = endpoints(args.archive, checkpoint_hashes, [cell.qkv.weight.asnumpy() for cell in attention])
    metadata = {"device": "Ascend", "mindspore": ms.__version__, "reference_result": digest(ref),
                "protocol": digest(protocol), "source": digest(Path(__file__)), "coefficients": COEFFICIENTS,
                "endpoint_sha256": checkpoint_hashes}
    metadata = json.loads(json.dumps(metadata))
    record = json.loads(args.output.read_text()) if args.output.is_file() else {"metadata": metadata, "rows": {}}
    if record["metadata"] != metadata:
        raise ValueError("This result belongs to a different correction-scale diagnostic")
    for key, paths in pairs.items():
        if key in record["rows"]:
            continue
        low, high = load_pair(*paths)
        row = {}
        for name, weights in bank.items():
            for cell, weight in zip(attention, weights):
                cell.qkv.weight.set_data(weight)
            row[name] = score_pair(high, predict_drct_float(model, low))
            if name in ("zero", "hr", "hat") and not np.allclose(row[name], reference["rows"][key][name], rtol=0, atol=1e-10):
                raise ValueError(f"Known control did not reproduce for {key} {name}: {row[name]}")
        record["rows"][key] = row
        save_record(args.output, record)
        print("VALUE_SCALE_ROW", key, row, flush=True)
    record["summary"] = summarize(record["rows"])
    save_record(args.output, record)
    print("VALUE_SCALE_COMPLETE", digest(args.output), record["summary"], flush=True)


if __name__ == "__main__":
    main()
