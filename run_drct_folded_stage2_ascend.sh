#!/usr/bin/env bash
set -euo pipefail

workspace=$(cd "${1:?Pass the cloud workspace directory}" && pwd)
run=${2:?Pass the persistent experiment directory}
mode=${3:-all}
shift $(( $# >= 3 ? 3 : $# )) || true
repo=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$run"
run=$(cd "$run" && pwd)
exec 9>"$run/.runner.lock"
flock -n 9 || { echo "A Stage-2 experiment is already running in $run" >&2; exit 1; }

set +u
source /usr/local/Ascend/cann/set_env.sh
set -u
npu-smi info >"$run/npu.txt"
if ! grep -q '910B4' "$run/npu.txt"; then
  echo "The registered Stage-2 experiment requires one Ascend 910B4" >&2
  exit 1
fi

args=("$workspace/prior" "$repo/results/drct_stage2_val_manifest.json" "$run")

found_train=0
search_roots=("$HOME/work")
[[ -d /cache/datasets ]] && search_roots+=(/cache/datasets)
while IFS= read -r -d '' hr_dir; do
  args+=(--train-dir "$(dirname "$hr_dir")")
  found_train=1
done < <(find "${search_roots[@]}" -path "$HOME/work/lost+found" -prune -o -type d \( -name DIV2K_train_HR -o -name Flickr2K_HR \) -print0)

while IFS= read -r -d '' val_dir; do
  args+=(--val-dir "$(dirname "$val_dir")")
done < <(find "${search_roots[@]}" -path "$HOME/work/lost+found" -prune -o -type d -name DIV2K_valid_HR -print0)

if [[ $found_train -eq 0 ]]; then
  echo "No DIV2K_train_HR or Flickr2K_HR directory found under ${search_roots[*]}; pass --train-dir explicitly" >&2
  exit 1
fi

entry="$repo/train_drct_folded_stage2.py"
python -u "$entry" "${args[@]}" "$@" --device Ascend --mode inputs >"$run/inputs.json"
cat "$run/inputs.json"
if [[ $mode == inputs ]]; then
  exit 0
fi

python -u "$entry" "${args[@]}" "$@" --device Ascend --mode "$mode" 2>&1 | tee -a "$run/$mode.log"

if [[ $mode == smoke ]]; then
  tar -czf "$run-smoke.tgz" -C "$run" npu.txt inputs.json smoke.log smoke/smoke.json
  sha256sum "$run-smoke.tgz"
elif [[ $mode == all || $mode == export ]]; then
  files=(npu.txt inputs.json)
  for f in "$mode.log" train/training.json wiseft/wiseft-result.json export/export-summary.json; do
    [[ -f "$run/$f" ]] && files+=("$f")
  done
  tar -czf "$run-results.tgz" -C "$run" "${files[@]}"
  sha256sum "$run-results.tgz"
fi
