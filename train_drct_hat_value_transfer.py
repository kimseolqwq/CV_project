"""Train matched DRCT-L value-projection adapters and merge them for evaluation on Ascend."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
from mindspore import nn, ops
import numpy as np

from drct_l import DRCTLarge, predict_drct_float, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from hat_l_mindspore import HATLarge
from pilot_drct_head import save_record
from prepare_drct_hat_value_transfer import CONTEXT, TARGET, TRAIN_COUNT, VALIDATION_IDS, pixel_digest
from prepare_hat_l_whole_probe import digest, image_paths
from probe_hat_l_whole_ascend import predict_hat, rgb8, score_pair
from region_pilot import load_model
from train_div2k import load_pair


RANK = 8
SEED = 120607
LEARNING_RATE = 1e-4
STEPS = 256
DEPLOY_PARAMS = 23_565_039
TRAIN_PARAMS = 234_240
ARMS = ("zero", "hr", "hat")
Y = np.array([65.481, 128.553, 24.966], dtype=np.float32) / np.float32(255)
CENTER = slice(2 * (CONTEXT - TARGET), 2 * (CONTEXT + TARGET))
ASSETS = {
    "teacher-folded.ckpt": "446812dc9906013e436d4e5caa077a006d6b63e7c76dd1e9542d66d4656ec01c",
    "kit/upsample-interior.npz": "e29468442a97c2cf7a3faca9d34204398a61933ba370176fd83ebd6161459538",
}


class ValueProjection(nn.Cell):
    def __init__(self, dense, index, rng):
        super().__init__()
        self.dense = dense
        width = dense.weight.shape[1]
        self.down = ms.Parameter(ms.Tensor(rng.standard_normal((RANK, width), dtype=np.float32) / np.sqrt(np.float32(width))),
                                 name=f"value_down_{index}")
        self.up = ms.Parameter(ms.Tensor(np.zeros((width, RANK), dtype=np.float32)), name=f"value_up_{index}")

    def combined_weight(self):
        split = 2 * self.dense.weight.shape[1]
        value = self.dense.weight[split:] + ops.matmul(self.up, self.down)
        return ops.concat((self.dense.weight[:split], value), axis=0)

    def construct(self, tokens):
        width = tokens.shape[-1]
        values = self.dense.matmul(tokens.reshape(-1, width), self.combined_weight())
        return self.dense.bias_add(values, self.dense.bias).reshape(tokens.shape[:-1] + (3 * width,))


def backbone(prior):
    model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), prior / "teacher-folded.ckpt"),
                                  prior / "kit/upsample-interior.npz")
    if sum(param.size for param in model.get_parameters()) != DEPLOY_PARAMS:
        raise ValueError("Unexpected deployable DRCT-L parameter count")
    return model


def projections(model):
    return [block.attn for group in model.layers for block in group.blocks]


def attach_adapters(model):
    for parameter in model.get_parameters():
        parameter.requires_grad = False
    rng = np.random.default_rng(SEED)
    for index, attention in enumerate(projections(model)):
        attention.qkv = ValueProjection(attention.qkv, index, rng)
        attention.qkv.down.name = f"value_down_{index}"
        attention.qkv.up.name = f"value_up_{index}"
    params = tuple(parameter for cell in projections(model) for parameter in (cell.qkv.down, cell.qkv.up))
    if sum(param.size for param in params) != TRAIN_PARAMS or len({p.name for p in params}) != len(params):
        raise ValueError(f"Unexpected adapter count or names: {len(params)} / {sum(p.size for p in params)} / {len({p.name for p in params})}")
    return params


def merge_and_check(model, image, mask):
    before = model(image, mask).asnumpy()
    values = []
    for attention in projections(model):
        adapter = attention.qkv
        weight = adapter.combined_weight().asnumpy()
        split = 2 * weight.shape[1]
        if not np.array_equal(weight[:split], adapter.dense.weight.asnumpy()[:split]):
            raise ValueError("Value projection update altered query or key weights")
        attention.qkv = adapter.dense
        attention.qkv.weight.set_data(ms.Tensor(weight))
        values.append(weight[split:].copy())
    after = model(image, mask).asnumpy()
    count = sum(param.size for param in model.get_parameters())
    floating = float(np.max(np.abs(before - after)))
    quantized = int(np.max(np.abs(rgb8(before).astype(np.int16) - rgb8(after).astype(np.int16))))
    if not np.isfinite(floating) or floating > 1e-5 or quantized > 1 or count != DEPLOY_PARAMS:
        raise ValueError(f"Merged model differs at inference: {floating}, {quantized}, {count}")
    return values, {"max_float_abs": floating, "max_quantized_abs": quantized, "parameters": count}


def load_cases(archive, protocol):
    if digest(archive) != protocol["archive_sha256"]:
        raise ValueError("Training pack checksum differs")
    with np.load(archive, allow_pickle=False) as pack:
        ids, low, high = pack["ids"].tolist(), pack["lr"], pack["hr_center"]
    if (ids != protocol["train_ids"] or len(set(ids)) != TRAIN_COUNT or
            low.shape != (TRAIN_COUNT, CONTEXT, CONTEXT, 3) or high.shape != (TRAIN_COUNT, TARGET * 4, TARGET * 4, 3) or
            low.dtype != np.uint8 or high.dtype != np.uint8):
        raise ValueError("Training pack shape, dtype or source IDs differ")
    for key, lr, hr in zip(ids, low, high):
        row = protocol["training_pairs"][key]
        if pixel_digest(lr) != row["lr_pixel_sha256"] or pixel_digest(hr) != row["hr_pixel_sha256"]:
            raise ValueError(f"Training pixels differ for {key}")
    return ids, low, high


def validation_inputs(protocol, roots):
    pairs, missing = {}, []
    if set(protocol["validation_pairs"]) != set(VALIDATION_IDS):
        raise ValueError("The validation source IDs differ")
    for key in VALIDATION_IDS:
        paths = []
        for name in image_paths(key):
            checksum = protocol["validation_pairs"][key][name]
            found = next((root / name for root in roots if (root / name).is_file() and digest(root / name) == checksum), None)
            if found is None:
                missing.append(name)
            paths.append(found)
        pairs[key] = paths
    return pairs, missing


def input_tensor(rgb):
    return ms.Tensor(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255)


def save_arrays(path, **arrays):
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, **arrays)
    path.with_suffix(".tmp").replace(path)


def targets(output, provenance, prior, teacher_ema, cases, indices):
    ids, low, high = cases
    index_path = output / "targets.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"provenance": provenance, "rows": {}}
    if index["provenance"] != provenance:
        raise ValueError("Existing training targets belong to another protocol")
    pending = []
    for i in sorted(set(indices)):
        file = output / f"target-{ids[i]}.npz"
        if not file.is_file() or digest(file) != index["rows"].get(ids[i], {}).get("sha256"):
            pending.append((i, file))
    if not pending:
        return index
    student = backbone(prior)
    with np.load(teacher_ema, allow_pickle=False) as weights:
        teacher = HATLarge(weights)
    teacher.set_train(False)
    ms.runtime.reset_peak_memory_stats()
    for i, file in pending:
        started = perf_counter()
        target = (high[i].astype(np.float32) / 255) @ Y
        reference = predict_drct_float(student, low[i])[CENTER, CENTER] @ Y
        label = predict_hat(teacher, low[i])[CENTER, CENTER] @ Y
        scale = np.float32(max(float(np.mean((reference - target)**2)), 1 / 255**2))
        save_arrays(file, hr=target, teacher=label, scale=scale)
        row = {"sha256": digest(file), "wall_seconds": perf_counter() - started,
               "peak_allocated_bytes": int(ms.runtime.max_memory_allocated()),
               "zero_mse": float(np.mean((reference - target)**2)), "hat_mse": float(np.mean((label - target)**2))}
        index["rows"][ids[i]] = row
        save_record(index_path, index)
        print("VALUE_TARGET", ids[i], row, flush=True)
    return index


def optimizer_state(params, opt):
    return (*params, *opt.moment1, *opt.moment2, opt.global_step, opt.beta1_power, opt.beta2_power)


def train_arm(arm, work, prior, provenance, cases, order):
    ids, low, _ = cases
    final = work / f"{arm}-merged.npz"
    record = work / f"{arm}-training.json"
    journal = work / f"{arm}-resume.npz"
    if record.is_file() and final.is_file():
        prior_record = json.loads(record.read_text())
        if (prior_record["provenance"] != provenance or prior_record["order"] != order or
                prior_record["weights_sha256"] != digest(final)):
            raise ValueError(f"Existing {arm} endpoint belongs to another run")
        return prior_record

    model = backbone(prior)
    mask = ms.Tensor(shifted_mask(CONTEXT, CONTEXT))
    example = input_tensor(low[order[0]])
    base = model(example, mask).asnumpy()
    params = attach_adapters(model)
    zero_diff = float(np.max(np.abs(base - model(example, mask).asnumpy())))
    if not np.isfinite(zero_diff) or zero_diff > 1e-6:
        raise ValueError(f"Zero-step adapter changed the base prediction: {zero_diff}")
    opt = nn.Adam(params, learning_rate=LEARNING_RATE)
    state = optimizer_state(params, opt)
    log = {"provenance": provenance, "order": order, "zero_max_abs": zero_diff, "losses": [],
           "gradient_checks": {}, "train_seconds": 0.0, "peak_allocated_bytes": 0}
    if journal.exists():
        with np.load(journal, allow_pickle=False) as saved:
            log = json.loads(str(saved["log"]))
            if log["provenance"] != provenance or log["order"] != order or len(log["losses"]) > len(order):
                raise ValueError("Training resume record belongs to another run")
            for i, parameter in enumerate(state):
                parameter.set_data(ms.Tensor(saved[f"state_{i}"]))
    luma = ms.Tensor(Y.reshape(1, 3, 1, 1))
    use_teacher = arm == "hat"

    def objective(image, truth, label, scale):
        pred = ops.sum(model(image, mask)[:, :, CENTER, CENTER] * luma, dim=1)
        hr_mse = ops.mean((pred - truth)**2)
        return (hr_mse + ops.mean((pred - label)**2)) * 0.5 / scale if use_teacher else hr_mse / scale

    grad = ms.value_and_grad(objective, None, params)
    ms.runtime.reset_peak_memory_stats()
    tick = perf_counter()
    for i in range(len(log["losses"]), len(order)):
        case = order[i]
        with np.load(work.parent / f"target-{ids[case]}.npz", allow_pickle=False) as arrays:
            value, gradients = grad(input_tensor(low[case]), *(ms.Tensor(arrays[n]) for n in ("hr", "teacher", "scale")))
        loss = float(value.asnumpy())
        if not np.isfinite(loss):
            raise ValueError(f"Nonfinite loss for {arm} at step {i + 1}")
        if i < 2:
            host = [gradient.asnumpy() for gradient in gradients]
            if not all(np.isfinite(item).all() for item in host):
                raise ValueError("Nonfinite value-projection gradients")
            active_down = sum(np.any(item != 0) for item in host[0::2])
            active_up = sum(np.any(item != 0) for item in host[1::2])
            if (i == 0 and (active_up != 60 or active_down != 0)) or (i == 1 and active_down != 60):
                raise ValueError(f"Unexpected gradient routing at step {i + 1}: {active_down}, {active_up}")
            log["gradient_checks"][str(i + 1)] = {"down": int(active_down), "up": int(active_up)}
        opt(gradients)
        log["losses"].append(loss)
        if (i + 1) % 16 == 0 or i + 1 == len(order):
            ms.runtime.synchronize()
            log["train_seconds"] += perf_counter() - tick
            log["peak_allocated_bytes"] = max(log["peak_allocated_bytes"], int(ms.runtime.max_memory_allocated()))
            save_arrays(journal, log=json.dumps(log), **{f"state_{j}": p.asnumpy() for j, p in enumerate(state)})
            print("VALUE_TRAIN", arm, i + 1, loss, log["train_seconds"], flush=True)
            tick = perf_counter()
    values, parity = merge_and_check(model, example, mask)
    save_arrays(final, **{f"value_{i}": value for i, value in enumerate(values)})
    log.update(merge=parity, weights_sha256=digest(final), trainable_parameters=TRAIN_PARAMS)
    save_record(record, log)
    return log


def summarize(rows):
    scores = {arm: np.array([row[arm] for row in rows.values()]) for arm in ARMS}
    difference = scores["hat"] - scores["zero"]
    paired = np.random.default_rng(SEED).integers(len(difference), size=(20_000, len(difference)))
    interval = np.quantile(difference[paired].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()
    psnr, ssim = map(float, difference.mean(axis=0))
    wins = int((difference[:, 0] > 0).sum())
    trimmed = float(np.sort(difference[:, 0])[:-1].mean())
    versus_hr = float((scores["hat"][:, 0] - scores["hr"][:, 0]).mean())
    return {"means": {key: value.mean(axis=0).tolist() for key, value in scores.items()},
            "hat_minus_zero": [psnr, ssim], "hat_minus_zero_ci95": interval, "psnr_wins": wins,
            "psnr_gain_without_largest_db": trimmed, "hat_minus_hr_psnr_db": versus_hr,
            "screen_passes": psnr >= 0.02 and wins >= 8 and ssim >= 0 and trimmed >= 0.01 and versus_hr >= 0.01}


def evaluate(work, prior, provenance, pairs, training):
    model = backbone(prior)
    arms = projections(model)
    zero = [attention.qkv.weight.asnumpy() for attention in arms]
    output = work / "result.json"
    context = {"provenance": provenance, "endpoints": {arm: row["weights_sha256"] for arm, row in training.items()}}
    result = json.loads(output.read_text()) if output.is_file() else {"context": context, "rows": {}}
    if result["context"] != context:
        raise ValueError("Screen belongs to another training run")
    weights = {"zero": zero}
    for arm, checksum in context["endpoints"].items():
        path = work / f"{arm}-merged.npz"
        if digest(path) != checksum:
            raise ValueError(f"Changed endpoint for {arm}")
        with np.load(path, allow_pickle=False) as merged:
            weights[arm] = [np.concatenate((base[:2 * base.shape[1]], merged[f"value_{i}"]), axis=0)
                            for i, base in enumerate(zero)]
    for key, paths in pairs.items():
        if key in result["rows"]:
            continue
        low, high = load_pair(*paths)
        row = {}
        for arm in ARMS:
            for attention, weight in zip(arms, weights[arm]):
                attention.qkv.weight.set_data(ms.Tensor(weight))
            row[arm] = score_pair(high, predict_drct_float(model, low))
        result["rows"][key] = row
        save_record(output, result)
        print("VALUE_SCORE", key, row, flush=True)
    result["decision"] = summarize(result["rows"])
    save_record(output, result)
    print("VALUE_TRANSFER_COMPLETE", digest(output), result["decision"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "teacher_kit", "protocol", "archive", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--data", action="append", type=Path, default=[])
    parser.add_argument("--mode", choices=("inputs", "smoke", "train", "run"), default="run")
    args = parser.parse_args()
    spec = json.loads(args.protocol.read_text())
    pairs, missing = validation_inputs(spec, args.data)
    cases = load_cases(args.archive, spec)
    if args.mode == "inputs":
        print(json.dumps({"training_sources": len(cases[0]), "validation_missing": missing}, indent=2))
        return
    if missing and args.mode == "run":
        parser.error(f"Missing manifest-matched validation inputs: {missing}")
    teacher_ema = args.teacher_kit / "hat-l-ema.npz"
    teacher_protocol = args.teacher_kit / "protocol.json"
    frozen_teacher = json.loads(teacher_protocol.read_text())
    if (digest(teacher_protocol) != digest(Path(__file__).parent / "results/hat_l_whole_probe_manifest.json") or
            digest(teacher_ema) != frozen_teacher["converted_ema_sha256"] or
            any(digest(args.prior / name) != checksum for name, checksum in ASSETS.items())):
        raise ValueError("Weight or reconstruction coefficient checksum differs")
    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE,
                   ascend_config={"precision_mode": "must_keep_origin_dtype", "conv_allow_hf32": False,
                                  "matmul_allow_hf32": False})
    repo = Path(__file__).resolve().parent
    sources = {name: digest(repo / name) for name in (
        Path(__file__).name, "drct_l.py", "drct_polyphase_tail.py", "hat_l_mindspore.py", "evaluate_set14.py",
        "probe_hat_l_whole_ascend.py", "prepare_drct_hat_value_transfer.py")}
    provenance = {"device": "Ascend", "mindspore": ms.__version__, "protocol": digest(args.protocol),
                  "teacher": digest(teacher_protocol), "sources": sources, "prior": ASSETS}
    rng = np.random.default_rng(SEED)
    order = rng.permutation(TRAIN_COUNT).tolist() + rng.permutation(TRAIN_COUNT).tolist()
    smoke_order = order[:2]
    train_order = smoke_order if args.mode == "smoke" else order
    target_directory = args.output / "targets"
    target_directory.mkdir(parents=True, exist_ok=True)
    targets(target_directory, provenance, args.prior, teacher_ema, cases, train_order)
    work = target_directory / ("smoke" if args.mode == "smoke" else "run")
    work.mkdir(exist_ok=True)
    training = {arm: train_arm(arm, work, args.prior, provenance, cases, train_order) for arm in ARMS[1:]}
    if args.mode == "smoke":
        save_record(work / "smoke.json", training)
        print("VALUE_TRANSFER_SMOKE_COMPLETE", digest(work / "smoke.json"), flush=True)
        return
    if len(train_order) != STEPS:
        raise ValueError("Training budget differs from the registered steps")
    if args.mode == "train":
        print("VALUE_TRANSFER_TRAIN_COMPLETE", {arm: log["weights_sha256"] for arm, log in training.items()}, flush=True)
        return
    evaluate(work, args.prior, provenance, pairs, training)


if __name__ == "__main__":
    main()
