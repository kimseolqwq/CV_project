#!/usr/bin/env bash
# Resilient CCF-A Phase 2 pipeline on Ascend 910B4:
#   0) Download & calibrate full DF2K (3,450 pairs) in /cache/datasets + evaluate v1 on untouched DIV2K_val80 (80 2K imgs)
#   1) Build 144x144 HAT-L teacher cache (/cache/hat_df2k_144) & train S4 (Cross-Arch HAT-L PSNR-Norm KD, 128x128)
#   2) Train S1+ (Spatial Pure Y-MSE, 128x128, 2,400 steps) from TOD-v1 anchor
#   3) Train S3+ (Multi-Scale HF + Hard-Patch Mining, 128x128, 1,800 steps) from TOD-v1 anchor
#   4) Train S2+ (Born-Again 8-View D4-SED from TOD-v1 teacher, 128x128, 1,200 steps)
#   5) Run zero-leakage Global vs. Stage-Wise SD-Soup on val12 + blind confirm8 and export verified v2 checkpoints
set -eo pipefail
set +u
source /usr/local/Ascend/cann/set_env.sh
set -u

REPO="${1:-$HOME/work/CV_project}"
WORK="$HOME/work/drct-dec03"
V2="$WORK/v2-tod"
DATA="/cache/datasets"
V1_CKPT="$WORK/final-tod-ema-zeroleak/export/soup-folded.ckpt"
V1_KERN="$WORK/final-tod-ema-zeroleak/export/soup-upsample-interior.npz"
HAT_EMA="$WORK/hat-l-whole-dec06/kit/hat-l-ema.npz"
MANIFEST="$REPO/results/drct_stage2_val_manifest.json"
VAL_DIR="$WORK/prior/val"

mkdir -p "$V2" "$DATA/DIV2K" "$DATA/Flickr2K"

echo "=== [0/5] Ensure DF2K (3,450 pairs) & DIV2K_valid in /cache/datasets ==="
dl_if_missing() {
  local dest="$1" primary="$2" fallback="$3"
  if [[ -f "$dest" && -s "$dest" ]]; then return 0; fi
  echo "Downloading $dest from $primary ..."
  curl -fL --retry 3 --connect-timeout 20 -o "$dest.tmp" "$primary" || \
    curl -fL --retry 3 --connect-timeout 20 -o "$dest.tmp" "$fallback"
  mv "$dest.tmp" "$dest"
}

if [[ ! -d "$DATA/DIV2K/DIV2K_train_HR" ]]; then
  dl_if_missing "$DATA/DIV2K_train_HR.zip" \
    "https://hf-mirror.com/datasets/deepinv/DIV2K/resolve/main/DIV2K_train_HR.zip" \
    "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
  unzip -q "$DATA/DIV2K_train_HR.zip" -d "$DATA/DIV2K"
  rm -f "$DATA/DIV2K_train_HR.zip"
fi

if [[ ! -d "$DATA/DIV2K/DIV2K_valid_HR" ]]; then
  dl_if_missing "$DATA/DIV2K_valid_HR.zip" \
    "https://hf-mirror.com/datasets/deepinv/DIV2K/resolve/main/DIV2K_valid_HR.zip" \
    "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
  unzip -q "$DATA/DIV2K_valid_HR.zip" -d "$DATA/DIV2K"
  rm -f "$DATA/DIV2K_valid_HR.zip"
fi

if [[ ! -d "$DATA/DIV2K/DIV2K_valid_LR_bicubic/X4" ]]; then
  dl_if_missing "$DATA/DIV2K_valid_LR_bicubic_X4.zip" \
    "https://hf-mirror.com/datasets/deepinv/DIV2K/resolve/main/DIV2K_valid_LR_bicubic_X4.zip" \
    "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_LR_bicubic_X4.zip"
  unzip -q "$DATA/DIV2K_valid_LR_bicubic_X4.zip" -d "$DATA/DIV2K"
  rm -f "$DATA/DIV2K_valid_LR_bicubic_X4.zip"
fi

if [[ ! -d "$DATA/Flickr2K/Flickr2K_HR" ]]; then
  dl_if_missing "$DATA/Flickr2K.zip" \
    "https://hf-mirror.com/datasets/yangtao9009/Flickr2K/resolve/main/Flickr2K.zip" \
    "https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar"
  if file "$DATA/Flickr2K.zip" | grep -qi "zip"; then
    unzip -q "$DATA/Flickr2K.zip" -d "$DATA/Flickr2K"
  else
    tar -xf "$DATA/Flickr2K.zip" -C "$DATA/Flickr2K"
  fi
  rm -f "$DATA/Flickr2K.zip"
  # Normalize nested Flickr2K/Flickr2K/Flickr2K_HR if present
  if [[ -d "$DATA/Flickr2K/Flickr2K/Flickr2K_HR" && ! -d "$DATA/Flickr2K/Flickr2K_HR" ]]; then
    mv "$DATA/Flickr2K/Flickr2K/Flickr2K_HR" "$DATA/Flickr2K/Flickr2K_HR"
  fi
fi

# Generate bit-exact MATLAB bicubic x4 LR for DIV2K_train + Flickr2K (calibrated vs 0801.png)
python -u "$REPO/prepare_df2k_cloud.py" \
  --calibrate-hr "$DATA/DIV2K/DIV2K_valid_HR/0801.png" \
  --calibrate-lr "$DATA/DIV2K/DIV2K_valid_LR_bicubic/X4/0801x4.png" \
  --pair "$DATA/DIV2K/DIV2K_train_HR" "$DATA/DIV2K/DIV2K_train_LR_bicubic/X4" \
  --pair "$DATA/Flickr2K/Flickr2K_HR" "$DATA/Flickr2K/Flickr2K_LR_bicubic/X4" \
  --workers 8 --manifest "$MANIFEST" --div2k-root "$DATA/DIV2K" --val-out "$VAL_DIR"

# Evaluate v1 on untouched DIV2K_val80 (80 full 2K validation images excluding val12 + confirm8)
if [[ ! -f "$WORK/ccfa-phase1/DIV2K_val80_v1_shape_aware.json" ]]; then
  echo "=== [0b] Evaluate TOD-v1 on Untouched DIV2K_val80 (80 2K images) ==="
  python -u "$REPO/benchmark_drct_shape_aware_x4.py" "$HOME/work/data" "$WORK/prior" DIV2K_val80 \
    "$WORK/ccfa-phase1/DIV2K_val80_v1_shape_aware.json" \
    --arch folded --ckpt "$V1_CKPT" --kernel "$V1_KERN" --area-threshold 16384 --device Ascend \
    --custom-lr-dir "$DATA/DIV2K/DIV2K_valid_LR_bicubic/X4" \
    --custom-hr-dir "$DATA/DIV2K/DIV2K_valid_HR" \
    --exclude-manifest "$MANIFEST"
fi

# Dump locked TOD-v1 folded ckpt to .npz anchor for warm-starting S1+ and S3+
V1_NPZ="$V2/tod_v1_anchor.npz"
if [[ ! -f "$V1_NPZ" ]]; then
  python -u - "$V1_CKPT" "$V1_NPZ" <<'PY'
import sys, numpy as np, mindspore as ms
from pathlib import Path
from drct_l import DRCTLarge
from region_pilot import load_model
from train_drct_folded_stage2 import snapshot_params, save_arrays
ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE)
m = load_model(DRCTLarge(groups=12, fold_projections=True), Path(sys.argv[1]))
save_arrays(Path(sys.argv[2]), **snapshot_params(m))
print("SAVED_V1_ANCHOR_NPZ", sys.argv[2])
PY
fi

echo "=== [1/5] Cache 144x144 HAT-L Crops & Train S4 (Cross-Arch HAT-L PSNR-Norm KD, 128x128) ==="
HAT_CACHE="/cache/hat_df2k_144"
if [[ ! -f "$HAT_CACHE/cache_manifest.json" ]]; then
  python -u "$REPO/fast_hat_teacher.py" "$HAT_EMA" "$MANIFEST" "$HAT_CACHE" \
    --train-dir "$DATA/DIV2K" --train-dir "$DATA/Flickr2K" \
    --device Ascend --crop 144 --seed 20261210
fi
python -u "$REPO/train_drct_hat_distill.py" "$WORK/prior" "$MANIFEST" "$HAT_CACHE" "$V2/s4-hat-kd-128" \
  --val-dir "$VAL_DIR" --device Ascend --mode train --arch folded --init-folded-ckpt "$V1_CKPT" \
  --patch 128 --margin 8 --micro-batch 1 --accum-steps 8 --steps 1800 --warmup 50 \
  --lr 1.2e-5 --min-lr 5e-7 --ema-decay 0.992 --grad-clip 1.0 --loss-mode psnr_norm \
  --w-kd 1.0 --w-hr 0.30 --w-rgb-mse 0.25 --w-ssim-kd 0.0 --w-ssim-hr 0.0 \
  --eval-every 300 --save-every 300 --seed 202612104

echo "=== [2/5] Train S1+ (Extended Spatial Pure Y-MSE, 128x128, 2,400 steps) ==="
python -u "$REPO/train_drct_folded_stage2.py" "$WORK/prior" "$MANIFEST" "$V2/s1-ymse-128" \
  --train-dir "$DATA/DIV2K" --train-dir "$DATA/Flickr2K" --val-dir "$VAL_DIR" \
  --device Ascend --mode train --init-npz "$V1_NPZ" \
  --patch 128 --micro-batch 1 --accum-steps 8 --steps 2400 --warmup 50 \
  --lr 1.2e-5 --min-lr 5e-7 --ema-decay 0.992 --grad-clip 1.0 \
  --w-y-mse 1.0 --w-rgb-mse 0.25 --w-ssim 0.0 --w-l1 0.0 \
  --eval-every 300 --save-every 300 --seed 202612101

echo "=== [3/5] Train S3+ (Multi-Scale HF Subband + Hard-Patch Mining, 128x128, 1,800 steps) ==="
python -u "$REPO/train_drct_folded_stage2.py" "$WORK/prior" "$MANIFEST" "$V2/s3-freq-hard-128" \
  --train-dir "$DATA/DIV2K" --train-dir "$DATA/Flickr2K" --val-dir "$VAL_DIR" \
  --device Ascend --mode train --init-npz "$V1_NPZ" \
  --patch 128 --micro-batch 1 --accum-steps 8 --steps 1800 --warmup 50 \
  --lr 1.2e-5 --min-lr 5e-7 --ema-decay 0.992 --grad-clip 1.0 \
  --w-y-mse 1.0 --w-rgb-mse 0.25 --w-hf-mse 2.5 --hard-patch-k 6 --w-ssim 0.0 --w-l1 0.0 \
  --eval-every 300 --save-every 300 --seed 202612103

echo "=== [4/5] Train S2+ (Born-Again 8-View D4-SED from TOD-v1 Teacher, 128x128, 1,200 steps) ==="
python -u "$REPO/train_drct_cwcab_stage2.py" "$WORK/prior" "$MANIFEST" "$V2/s2-d4sed8-128" \
  --train-dir "$DATA/DIV2K" --train-dir "$DATA/Flickr2K" --val-dir "$VAL_DIR" \
  --device Ascend --mode train --arch folded --init-folded-ckpt "$V1_CKPT" --teacher-ckpt "$V1_CKPT" \
  --patch 128 --micro-batch 1 --accum-steps 8 --steps 1200 --warmup 50 \
  --lr 1.0e-5 --min-lr 5e-7 --ema-decay 0.992 --grad-clip 1.0 \
  --w-y-mse 1.0 --w-rgb-mse 0.25 --w-ssim 0.0 --w-l1 0.0 --sed-weight 0.5 --d4-views 8 \
  --eval-every 300 --save-every 300 --seed 202612102

echo "=== [5/5] Zero-Leakage 4-Way Global vs. Stage-Wise SD-Soup on val12 + confirm8 ==="
python -u "$REPO/stage_wise_soup_drct.py" "$WORK/prior" "$MANIFEST" "$VAL_DIR" "$V2/sd-soup-v2" \
  --anchor-ckpt "$V1_CKPT" \
  --spec "S1p=$V2/s1-ymse-128/train/final-ema.npz" \
  --spec "S2p=$V2/s2-d4sed8-128/train/final-ema.npz" \
  --spec "S3p=$V2/s3-freq-hard-128/train/final-ema.npz" \
  --spec "S4_HAT=$V2/s4-hat-kd-128/train/final-ema.npz" \
  --device Ascend --groups 12 --denom 4 --sd-rounds 2

echo "CCFA_PHASE2_TOD_V2_COMPLETE"
