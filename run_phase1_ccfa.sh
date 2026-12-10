#!/usr/bin/env bash
set -eo pipefail
set +u
source /usr/local/Ascend/cann/set_env.sh
set -u

OUT="${1:-$HOME/work/drct-dec03/ccfa-phase1}"
REPO="${2:-$HOME/work/CV_project}"
CKPT="$HOME/work/drct-dec03/final-tod-ema-zeroleak/export/soup-folded.ckpt"
KERN="$HOME/work/drct-dec03/final-tod-ema-zeroleak/export/soup-upsample-interior.npz"
S1="$HOME/work/drct-dec03/stage2-ymse-fast/train/final-ema.npz"
S2="$HOME/work/drct-dec03/stage2-d4sed-fast/train/final-ema.npz"
S3="$HOME/work/drct-dec03/stage2-freq-hard-fast/train/final-ema.npz"

mkdir -p "$OUT"

echo "=== [1/4] Set5 Zero-Leakage Benchmark ==="
python -u "$REPO/benchmark_drct_shape_aware_x4.py" "$HOME/work/data" "$HOME/work/drct-dec03/prior" Set5 \
  "$OUT/Set5_shape_aware.json" --arch folded --ckpt "$CKPT" --kernel "$KERN" \
  --area-threshold 16384 --time-all --device Ascend

echo "=== [2/4] Mechanistic Orthogonality + LMC + FFT/Directional Spectra ==="
python -u "$REPO/analyze_mechanistic_tod.py" "$HOME/work/data" "$HOME/work/drct-dec03/prior" \
  "$REPO/results/drct_stage2_val_manifest.json" "$HOME/work/drct-dec03/prior/val" \
  "$S1" "$S2" "$S3" "$OUT/mechanistic_tod_v1.json" \
  --area-threshold 16384 --device Ascend --urban-stride 5

echo "=== [3/4] Precision (BF16/FP16) + BatchedPolyphase + CachedBias + JIT Probe ==="
python -u "$REPO/probe_drct_precision_and_polyphase.py" "$HOME/work/data" "$HOME/work/drct-dec03/prior" \
  "$CKPT" "$KERN" "$OUT/precision_and_polyphase_probe.json" \
  --area-threshold 16384 --device Ascend --warmups 2 --repeats 6

echo "=== [4/4] Stage-Wise Decoupled Soup (SD-Soup) on v1 ==="
python -u "$REPO/stage_wise_soup_drct.py" "$HOME/work/drct-dec03/prior" \
  "$REPO/results/drct_stage2_val_manifest.json" "$HOME/work/drct-dec03/prior/val" "$OUT/sd-soup-v1" \
  --spec "S1=$S1" --spec "S2=$S2" --spec "S3=$S3" \
  --device Ascend --groups 12 --denom 4 --sd-rounds 2

echo "CCFA_PHASE1_ALL_COMPLETE"
