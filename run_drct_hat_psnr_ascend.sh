#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")" && pwd)
prior="$HOME/work/drct-dec03/prior"
manifest="$repo/results/drct_stage2_val_manifest.json"
cache_dir="/cache/hat_df2k_128"
smoke_dir="/cache/hat-psnr-smoke"
out_dir="$HOME/work/drct-dec03/stage2-hat-psnr-df2k"

set +u
source /usr/local/Ascend/cann/set_env.sh
set -u

crop_count=$(ls -1 "$cache_dir"/crop_*.npz 2>/dev/null | wc -l)
if [ "$crop_count" -lt 3400 ]; then
  echo "Expected >= 3400 cached crops in $cache_dir, got $crop_count" >&2
  exit 1
fi
echo "CACHE_VERIFIED count=$crop_count"

mkdir -p "$smoke_dir" "$out_dir"

echo "=== STEP 1: Ascend 12-group psnr_norm KD smoke ==="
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
  --loss-mode psnr_norm \
  --patch 96 \
  --margin 8 \
  --micro-batch 2 \
  --accum-steps 8 \
  --w-kd 1.0 \
  --w-hr 0.25 \
  --w-ssim-kd 0.0 \
  --w-ssim-hr 0.0 \
  --lr 2e-5

echo "=== STEP 2: Ascend full-network PSNR-normalized HAT-L -> Folded DRCT-L KD ==="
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
  --loss-mode psnr_norm \
  --patch 96 \
  --margin 8 \
  --micro-batch 2 \
  --accum-steps 8 \
  --steps 1200 \
  --warmup 100 \
  --lr 2e-5 \
  --min-lr 1e-6 \
  --ema-decay 0.99 \
  --grad-clip 1.0 \
  --w-kd 1.0 \
  --w-hr 0.25 \
  --w-charb 0.0 \
  --w-ssim-kd 0.0 \
  --w-ssim-hr 0.0 \
  --eval-every 150 \
  --save-every 150 \
  --seed 20261207
