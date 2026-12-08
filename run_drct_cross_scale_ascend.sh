#!/usr/bin/env bash
set -eo pipefail

workspace=$(cd "${1:?Pass the persistent drct-dec03 directory}" && pwd)
run=${2:?Pass the persistent experiment directory}
repo=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$run"
run=$(cd "$run" && pwd)
exec 9>"$run/.runner.lock"
flock -n 9 || { echo "The cross-scale diagnostic is already running" >&2; exit 1; }

args=("$workspace/prior" "$repo/results/drct-cross-scale-protocol.json" "$run/result.json")
if [[ -d "$workspace/data/DIV2K_valid_HR" ]]; then
  args+=(--data "$workspace/data")
fi
while IFS= read -r -d '' hr_dir; do
  args+=(--data "$(dirname "$hr_dir")")
done < <(find "$HOME/work" -path "$HOME/work/lost+found" -prune -o -type d -name DIV2K_valid_HR -print0)

# A self-contained checkout supplies its own model files. The overlay can reuse the verified copy.
if [[ ! -f "$repo/drct_l.py" ]]; then
  export PYTHONPATH="$workspace/value-transfer-dec06/code${PYTHONPATH:+:$PYTHONPATH}"
fi
python -u "$repo/probe_drct_cross_scale.py" "${args[@]}" --check-inputs | tee "$run/inputs.json"
source /usr/local/Ascend/cann/set_env.sh
npu-smi info >"$run/npu.txt"
grep -q '910B4' "$run/npu.txt"
python -u "$repo/probe_drct_cross_scale.py" "${args[@]}" 2>&1 | tee -a "$run/run.log"
(
    cd "$run"
    sha256sum result.json inputs.json npu.txt run.log >SHA256SUMS
    tar -czf "$run-results.tgz" result.json inputs.json npu.txt run.log SHA256SUMS
    sha256sum "$run-results.tgz"
)
