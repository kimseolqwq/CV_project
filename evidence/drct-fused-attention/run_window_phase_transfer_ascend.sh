#!/usr/bin/env bash
# Run from ~/work/drct-dec03 in the ModelArts terminal.
set -eo pipefail

archive=window-phase-transfer-inputs.tgz
plan=phase-transfer/window-phase-transfer-plan.json
printf '%s  %s\n' '30cb63eab982892a077c409270f0ec785f8b6d0fe5ce7a04ae9ca645e6042c83' "$archive" | sha256sum -c -
printf '%s  %s\n' 'f088c5f117a1776e245158fba31960a4fbfcb3f5bcd4f93f330975fc76d5c0ce' probe_drct_fused_attention.py | sha256sum -c -
if [[ ! -d phase-transfer/val ]]; then
    staging=$(mktemp -d .phase-transfer.XXXXXX)
    tar -xzf "$archive" -C "$staging"
    mv "$staging/phase-transfer" .
    rmdir "$staging"
fi
printf '%s  %s\n' '618cd6253509ceaa76d4c2a97045eaea97259bb67412610be37a617501ff2c76' "$plan" | sha256sum -c -

run_id="phase-transfer-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir "$run_id"
if [[ "${1:-}" != --preflight-only ]]; then
    source /usr/local/Ascend/cann/set_env.sh
    npu-smi info > "$run_id/npu.txt"
fi
export PYTHONPATH="$PWD/phase-scan:$PWD:$PWD/prior/kit:${PYTHONPATH:-}"

phase_main() {
    python -u -c '
import json
import sys
from pathlib import Path
import probe_drct_window_phase as experiment

plan = json.loads(Path(sys.argv.pop(1)).read_text())
experiment.IDS = tuple(plan["oracle_only_ids"])
experiment.main()
' "$plan" phase-transfer/val prior "$@"
}

phase_main "$run_id/preflight.json" --plan-only 2>&1 | tee "$run_id/preflight.log"
python - "$plan" "$run_id/preflight.json" <<'PY'
import json
import sys
from pathlib import Path

plan, actual = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
assert actual["device"] is None
assert actual["code_sha256"] == plan["code_sha256"]
assert list(actual["rows"]) == plan["oracle_only_ids"]
assert actual["rows"] == plan["rows"]
print("Verified all 12 image pairs and 192 phase choices")
PY
if [[ "${1:-}" == --preflight-only ]]; then
    exit
fi
phase_main "$run_id/result.json" 2>&1 | tee "$run_id/result.log"
grep -q '^WINDOW_PHASE_COMPLETE ' "$run_id/result.log"
cp "$plan" "$run_id/"
tar -czf "$run_id.tgz" "$run_id"
sha256sum "$run_id.tgz"
