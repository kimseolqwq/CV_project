#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")" && pwd)
prior="$HOME/work/drct-dec03/prior"
hat_ema="$HOME/work/drct-dec03/hat-l-whole-dec06/kit/hat-l-ema.npz"
manifest="$repo/results/drct_stage2_val_manifest.json"
cache_dir="/cache/hat_df2k_128"
smoke_dir="/cache/hat-kd-smoke"
out_dir="$HOME/work/drct-dec03/stage2-hat-distill-df2k"

set +u
source /usr/local/Ascend/cann/set_env.sh
set -u

mkdir -p "$cache_dir" "$smoke_dir" "$out_dir"

echo "=== STEP 1: Cache HAT-L 128x128 crops on DF2K ==="
python -u "$repo/fast_hat_teacher.py" \
  "$hat_ema" \
  "$manifest" \
  "$cache_dir" \
  --train-dir /cache/datasets/DIV2K \
  --train-dir /cache/datasets/Flickr2K \
  --crop 128 \
  --device Ascend

echo "=== STEP 2: Ascend 12-group KD smoke ==="
python -u "$repo/train_drct_hat_distill.py" \
  "$prior" \
  "$manifest" \
  "$cache_dir" \
  "$smoke_dir" \
  --val-dir "$prior/val" \
  --val-dir "$HOME/work/drct-dec03/phase-transfer/val" \
  --device Ascend \
  --arch folded \
  --mode smoke \
  --patch 96 \
  --margin 8 \
  --micro-batch 2 \
  --accum-steps 4

echo "=== STEP 3: Ascend full-network HAT-L -> Folded DRCT-L distillation ==="
python -u "$repo/train_drct_hat_distill.py" \
  "$prior" \
  "$manifest" \
  "$cache_dir" \
  "$out_dir" \
  --val-dir "$prior/val" \
  --val-dir "$HOME/work/drct-dec03/phase-transfer/val" \
  --device Ascend \
  --arch folded \
  --mode all \
  --patch 96 \
  --margin 8 \
  --micro-batch 2 \
  --accum-steps 4 \
  --steps 1600 \
  --warmup 100 \
  --lr 5e-5 \
  --min-lr 2e-6 \
  --ema-decay 0.995 \
  --eval-every 200 \
  --save-every 200
