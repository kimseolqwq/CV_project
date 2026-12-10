#!/usr/bin/env bash
# CCF-A Phase 4: Cross-backbone generalization proof on HAT-L (40.85M, CVPR 2023)
# Trains 3 decoupled specialists (ymse / freq_hard / d4sed) on DF2K 96x96, merges 50/25/25,
# installs BatchedPolyphaseTail + Shape-Aware FusedWindowAttention, and evaluates Set5/Set14/BSD100/Urban100.
set -eo pipefail
set +u
source /usr/local/Ascend/cann/set_env.sh
set -u

REPO="${1:-$HOME/work/CV_project}"
WORK="$HOME/work/drct-dec03"
OUT="$WORK/hat-l-tod"
DATA="/cache/datasets"
HAT_EMA="$WORK/hat-l-whole-dec06/kit/hat-l-ema.npz"
MANIFEST="$REPO/results/drct_stage2_val_manifest.json"
VAL_DIR="$WORK/prior/val"

mkdir -p "$OUT"

echo "=== [1/4] HAT-L Specialist 1: Spatial Pure Y-MSE (800 steps) ==="
python -u "$REPO/train_hat_l_tod.py" train "$HAT_EMA" "$MANIFEST" "$OUT/s1-ymse" \
  --objective ymse --train-dir "$DATA/DIV2K" --train-dir "$DATA/Flickr2K" --val-dir "$VAL_DIR" \
  --device Ascend --groups 12 --patch 96 --micro-batch 1 --accum-steps 8 \
  --steps 800 --warmup 40 --lr 1.5e-5 --min-lr 1e-6 --eval-every 200 --save-every 200 --seed 20261221

echo "=== [2/4] HAT-L Specialist 2: Multi-Scale HF + Hard-Patch Mining (400 steps) ==="
python -u "$REPO/train_hat_l_tod.py" train "$HAT_EMA" "$MANIFEST" "$OUT/s3-freq-hard" \
  --objective freq_hard --train-dir "$DATA/DIV2K" --train-dir "$DATA/Flickr2K" --val-dir "$VAL_DIR" \
  --device Ascend --groups 12 --patch 96 --micro-batch 1 --accum-steps 8 \
  --steps 400 --warmup 30 --lr 1.5e-5 --min-lr 1e-6 --w-hf-mse 2.0 --hard-patch-k 4 \
  --eval-every 200 --save-every 200 --seed 20261222

echo "=== [3/4] HAT-L Specialist 3: 4-View D4-SED Geometric Equivariance (400 steps) ==="
python -u "$REPO/train_hat_l_tod.py" train "$HAT_EMA" "$MANIFEST" "$OUT/s2-d4sed" \
  --objective d4sed --train-dir "$DATA/DIV2K" --train-dir "$DATA/Flickr2K" --val-dir "$VAL_DIR" \
  --device Ascend --groups 12 --patch 96 --micro-batch 1 --accum-steps 8 \
  --steps 400 --warmup 30 --lr 1.2e-5 --min-lr 1e-6 --sed-weight 0.5 \
  --eval-every 200 --save-every 200 --seed 20261223

echo "=== [4/4] HAT-L-TOD (Step-Proportional 50/25/25 + BatchedPolyphase + Shape-Aware) 219-Image Eval ==="
python -u "$REPO/train_hat_l_tod.py" eval "$HOME/work/data" "$HAT_EMA" "$OUT/hat_l_tod_eval_219.json" \
  --spec-npz "$OUT/s1-ymse/train/final-ema.npz" \
  --spec-npz "$OUT/s2-d4sed/train/final-ema.npz" \
  --spec-npz "$OUT/s3-freq-hard/train/final-ema.npz" \
  --weights 0.5,0.25,0.25 --datasets Set5 Set14 BSD100 Urban100 \
  --area-threshold 16384 --device Ascend --groups 12

echo "CCFA_PHASE4_HAT_L_TOD_COMPLETE"
