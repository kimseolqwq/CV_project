#!/usr/bin/env bash
# Compare all three frozen models on full DIV2K images in one Ascend session.
set -eo pipefail
if [[ $# != 4 ]]; then
    echo "usage: $0 VALIDATION ORIGINAL_CKPT FOLDED_CKPT OUTPUT_DIR" >&2
    exit 2
fi
kit=$(cd "$(dirname "$0")" && pwd)
validation=$(cd "$1" && pwd)
raw=$(realpath "$2")
folded=$(realpath "$3")
mkdir -p "$4"
out=$(cd "$4" && pwd)
if [[ -r /usr/local/Ascend/cann/set_env.sh ]]; then
    source /usr/local/Ascend/cann/set_env.sh
fi
export PYTHONUNBUFFERED=1
cd "$kit"
sha256sum -c SHA256SUMS
python - "$raw" "$folded" <<'PY'
import hashlib, json, sys
from pathlib import Path
ref=json.loads(Path("drct_projection_fold_cpu.json").read_text())
for path,arm in zip(sys.argv[1:],("original","folded")):
    with open(path,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ref[arm+"_sha256"]:
            raise ValueError(arm+" checkpoint does not match")
PY
for id in 804 816 828 840 852 876 888 900; do
    args=()
    if [[ "$id" == 804 || "$id" == 888 ]]; then args+=(--timed); fi
    result="$out/paired-$id.json"
    if [[ ! -f "$result" ]]; then
        python measure_drct_fold_pair.py "$validation" "$raw" "$folded" "$result" --id "$id" --device Ascend \
          --polyphase upsample-interior.npz --polyphase-probe drct_upsample_fold_probe_cpu.json "${args[@]}"
    fi
done
for arm in original folded polyphase; do
    checkpoint=$raw
    args=()
    if [[ "$arm" != original ]]; then checkpoint=$folded; args+=(--fold-projections); fi
    if [[ "$arm" == polyphase ]]; then args+=(--polyphase upsample-interior.npz --polyphase-probe drct_upsample_fold_probe_cpu.json); fi
    result="$out/memory-$arm.json"
    if [[ ! -f "$result" ]]; then
        python benchmark_drct_images.py "$validation" "$checkpoint" "$result" --groups 12 --device Ascend \
          --ids 804 888 --warmup 1 --passes 1 "${args[@]}"
    fi
done
