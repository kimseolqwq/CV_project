#!/usr/bin/env bash
set -e
if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
  source /usr/local/Ascend/cann/set_env.sh
fi
set -u -o pipefail
py=${PYTHON:-python}
cd "$(dirname "$0")"
old_pack=${1:-../ascend-sr-benchmark}
out=${2:-region-timings}
if [[ -e "$out" || -e "$out.zip" ]]; then
  echo "Choose a new timing output directory" >&2
  exit 2
fi
sha256sum -c SHA256SUMS
"$py" - "$old_pack" <<'PY'
import hashlib, json, sys
from pathlib import Path
old = Path(sys.argv[1])/"weights"
cfg = json.loads(Path("compact-policy.json").read_text())["config"]
for name,key in [("baseline","compact_sha256"), ("drct-l","drct_sha256")]:
    if hashlib.sha256((old/(name+".ckpt")).read_bytes()).hexdigest() != cfg[key]:
        raise SystemExit(f"Unexpected {name} checkpoint in base pack")
PY
mkdir "$out"
if command -v npu-smi >/dev/null; then npu-smi info > "$out/npu-info.txt"; fi
run_model() {
  local name="$1" policy="$2"
  shift 2
  "$py" benchmark_region.py "$policy" crops "$out/$name.json" --device Ascend --pre-cropped "$@"
}
compact="$old_pack/weights/baseline.ckpt"
drct="$old_pack/weights/drct-l.ckpt"
rlfn=weights/rlfn-ntire.ckpt
run_model compact compact --compact "$compact"
run_model rlfn rlfn --rlfn "$rlfn"
run_model drct dense_drct --drct "$drct"
run_model compact-edge edge --compact "$compact" --drct "$drct"
run_model compact-learned learned --compact "$compact" --drct "$drct" --pilot-result compact-policy.json
run_model rlfn-edge edge --fast-model rlfn --rlfn "$rlfn" --drct "$drct"
run_model rlfn-learned learned --rlfn "$rlfn" --drct "$drct" --pilot-result rlfn-policy.json

"$py" -m zipfile -c "$out.zip" "$out"
