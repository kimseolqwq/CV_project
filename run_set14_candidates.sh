#!/usr/bin/env bash
# Score the single checkpoint selected on DIV2K against original DRCT-L.
set -euo pipefail

repo=$(cd "$(dirname "$0")" && pwd)
work=${1:?Pass the workspace containing prior/}
data=${2:?Pass the dataset root containing Set14/image_SRF_4/}
run=${3:?Pass the confirmed Stage-2 evaluation directory}
out=${4:-$run/set14.json}

ckpt=$run/export/stage2-folded.ckpt
kernel=$run/export/stage2-upsample-interior.npz
python - "$run" "$ckpt" "$kernel" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

run, ckpt, kernel = map(Path, sys.argv[1:])
validation = run / "wiseft/wiseft-result.json"
wise = json.loads(validation.read_text())
export = json.loads((run / "export/export-summary.json").read_text())
if (wise["context"].get("evaluation_protocol") != "original-folded-anchor-v2"
        or wise["selection"]["overall_pass"] is not True
        or export["validation_sha256"] != digest(validation)
        or export["candidate_sha256"] != wise["context"]["candidate_sha256"]
        or export["alpha"] != wise["selection"]["selected_alpha"]):
    raise SystemExit("Set14 requires a frozen candidate that passed both DIV2K splits")
if digest(ckpt) != export["ckpt_sha256"] or digest(kernel) != export["kernel_sha256"]:
    raise SystemExit("The checkpoint or polyphase kernel differs from the confirmed export")
PY

mkdir -p "$(dirname "$out")"
set +u
source /usr/local/Ascend/cann/set_env.sh
set -u
npu-smi info >"$out.npu.txt"
grep -q '910B4' "$out.npu.txt"
python -u "$repo/benchmark_drct_shape_aware_x4.py" "$data" "$work/prior" Set14 "$out" \
    --ckpt "$ckpt" --kernel "$kernel" --device Ascend
