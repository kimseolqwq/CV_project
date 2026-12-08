#!/usr/bin/env bash
# Score all available folded DRCT-L Stage-2 candidates and blends on Set14 x4 (Ascend).
set -euo pipefail

repo=$(cd "$(dirname "$0")" && pwd)
work=${1:-$HOME/work/drct-dec03}
pairs=${2:-$HOME/work/data/Set14/image_SRF_4}
out=${3:-$work/set14-candidates/set14-candidates.json}
mkdir -p "$(dirname "$out")"

set +u
source /usr/local/Ascend/cann/set_env.sh
set -u

kd=$work/stage2-hat-psnr-df2k/train/best-ema.npz
y1=$work/stage2-ymse-df2k/train/final-ema.npz
y1raw=$work/stage2-ymse-df2k/train/final-raw.npz
c2=$work/stage2-ymse-df2k-c2/train/final-ema.npz
c2best=$work/stage2-ymse-df2k-c2/train/best-ema.npz

cands=()
add() { cands+=(--cand "$1"); }
[[ -f $kd ]] && add "kd_a0.50=$kd:0.5" && add "kd_a1.00=$kd:1.0"
[[ -f $y1 ]] && add "y1_a1.00=$y1:1.0" && add "y1_a0.75=$y1:0.75"
[[ -f $y1raw ]] && add "y1raw=$y1raw:1.0"
[[ -f $kd && -f $y1 ]] && add "soup_kd0.25_y1_0.75=$kd:0.25,$y1:0.75" \
  && add "soup_kd0.25_y1_0.50=$kd:0.25,$y1:0.5" && add "soup_kd0.50_y1_0.50=$kd:0.5,$y1:0.5"
[[ -f $c2 ]] && add "c2_a1.00=$c2:1.0"
[[ -f $c2best ]] && add "c2best_a1.00=$c2best:1.0"
[[ -f $kd && -f $c2 ]] && add "soup_kd0.25_c2_0.75=$kd:0.25,$c2:0.75" \
  && add "soup_kd0.25_c2_0.50=$kd:0.25,$c2:0.5" && add "soup_kd0.50_c2_0.50=$kd:0.5,$c2:0.5"

echo "SET14_CANDIDATE_COUNT $(( ${#cands[@]} / 2 + 1 ))"
python -u "$repo/eval_set14_candidates.py" "$work/prior" "$pairs" "$out" --device Ascend "${cands[@]}"
