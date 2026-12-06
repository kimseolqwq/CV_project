#!/usr/bin/env bash
set -euo pipefail

mode=${1:-screen}
if [[ $mode != inputs && $mode != calibrate && $mode != screen ]]; then
  printf 'Usage: %s [inputs|calibrate|screen]\n' "$0" >&2
  exit 2
fi
run_dir=$(cd "$(dirname "$0")" && pwd)
workspace=$(dirname "$run_dir")
cd "$workspace"
kit="$run_dir/kit"
probe="$run_dir/probe_hat_l_whole_ascend.py"
data_args=()
while IFS= read -r -d '' hr_dir; do
  data_args+=(--data "$(dirname "$hr_dir")")
done < <(find "$HOME/work" -path "$HOME/work/lost+found" -prune -o -type d -name DIV2K_valid_HR -print0)

if [[ $mode == inputs ]]; then
  exec python "$probe" prior "$kit" "$run_dir/result.json" "${data_args[@]}" --check-inputs
fi

python - "$run_dir" <<'PY' 2>&1 | tee -a "$run_dir/preflight.log"
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

run = Path(sys.argv[1])
kit = run / "kit"
protocol = json.loads((kit / "protocol.json").read_text())
upload = json.loads((run / "upload-manifest.json").read_text())

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

ema = kit / "hat-l-ema.npz"
reference = kit / "calibration-hat.npy"
low = kit / "calibration-lr.npy"
try:
    low_ok = hashlib.sha256(np.load(low, allow_pickle=False).tobytes()).hexdigest() == protocol["calibration_lr_pixel_sha256"]
except (OSError, ValueError):
    low_ok = False
if not (ema.is_file() and digest(ema) == protocol["converted_ema_sha256"]
        and reference.is_file() and digest(reference) == protocol["calibration_prediction_sha256"]
        and low_ok):
    parts = [run / "incoming" / name for name in sorted(upload["parts"])]
    invalid = [part.name for part in parts if not part.is_file() or
               digest(part) != upload["parts"][part.name]["sha256"]]
    if invalid:
        sys.exit("Missing or invalid upload parts: " + ", ".join(invalid))
    combined = subprocess.check_output(["cat", *parts])
    if hashlib.sha256(combined).hexdigest() != upload["tar_sha256"]:
        sys.exit("Combined upload digest differs")
    subprocess.run(["tar", "-xf", "-", "-C", str(kit)], input=combined, check=True)
    print("Verified and extracted the seven uploaded weight parts")
else:
    print("Reused the verified HAT-L checkpoint and calibration data")
PY

set +u
source /usr/local/Ascend/cann/set_env.sh
set -u
export PYTHONPATH="$workspace:$workspace/prior/kit:${PYTHONPATH:-}"
if [[ ! -s $run_dir/npu.txt ]]; then
  npu-smi info >"$run_dir/npu.txt"
fi
if [[ $mode == calibrate ]]; then
  python -u "$probe" prior "$kit" "$run_dir/calibration.json" --parity-only 2>&1 | tee -a "$run_dir/calibration.log"
  exit
fi

if [[ ! -f $run_dir/result.json || ! -f $run_dir/run.log ]] ||
   ! grep -Fq "HAT_L_WHOLE_COMPLETE $(sha256sum "$run_dir/result.json" | cut -d' ' -f1) " "$run_dir/run.log"; then
  python -u "$probe" prior "$kit" "$run_dir/result.json" "${data_args[@]}" 2>&1 | tee -a "$run_dir/run.log"
fi
tar -czf "$run_dir-results.tgz" -C "$run_dir" result.json run.log preflight.log npu.txt kit/protocol.json \
  hat_l_mindspore.py probe_hat_l_whole_ascend.py prepare_hat_l_whole_probe.py run_hat_l_whole_ascend.sh
sha256sum "$run_dir-results.tgz"
