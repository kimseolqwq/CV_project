#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")" && pwd)
hat_ema="$HOME/work/drct-dec03/hat-l-whole-dec06/kit/hat-l-ema.npz"
manifest="$repo/results/drct_stage2_val_manifest.json"
val_dir="$HOME/work/drct-dec03/prior/val"
screen_json="$HOME/work/drct-dec03/stage2-hat-slim-7g/screen_7g.json"
smoke_dir="/cache/hat-slim-smoke"
out_dir="$HOME/work/drct-dec03/stage2-hat-slim-7g"

set +u
source /usr/local/Ascend/cann/set_env.sh
set -u

mkdir -p "$smoke_dir" "$out_dir"

echo "=== STEP 1: Sensitivity-guided HAT-L 12G -> 7G screen ==="
if [ ! -f "$screen_json" ]; then
  python -u "$repo/screen_hat_groups.py" \
    "$hat_ema" \
    "$manifest" \
    "$screen_json" \
    --val-dir "$val_dir" \
    --device Ascend \
    --keep-k 7
fi

keep_indices=$(python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(",".join(map(str, d["selected_indices"])))' "$screen_json")
echo "SELECTED_KEEP_INDICES=$keep_indices"

echo "=== STEP 2: Ascend HAT-Slim-7G self-distillation smoke ==="
python -u "$repo/train_hat_slim_distill.py" \
  "$hat_ema" \
  "$manifest" \
  "$smoke_dir" \
  --train-dir /cache/datasets/DIV2K \
  --train-dir /cache/datasets/Flickr2K \
  --val-dir "$val_dir" \
  --device Ascend \
  --mode smoke \
  --keep-indices "$keep_indices" \
  --patch 96 \
  --micro-batch 1 \
  --accum-steps 8

echo "=== STEP 3: Ascend HAT-Slim-7G layer-aligned feature + output self-distillation ==="
python -u "$repo/train_hat_slim_distill.py" \
  "$hat_ema" \
  "$manifest" \
  "$out_dir" \
  --train-dir /cache/datasets/DIV2K \
  --train-dir /cache/datasets/Flickr2K \
  --val-dir "$val_dir" \
  --device Ascend \
  --mode all \
  --keep-indices "$keep_indices" \
  --patch 96 \
  --micro-batch 1 \
  --accum-steps 8 \
  --steps 1600 \
  --feat-steps 1000 \
  --warmup 100 \
  --lr 1e-4 \
  --min-lr 2e-6 \
  --ema-decay 0.995 \
  --eval-every 200 \
  --save-every 200
