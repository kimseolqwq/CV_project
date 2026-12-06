#!/usr/bin/env bash
set -euo pipefail

workspace=$(cd "${1:?Pass the cloud workspace directory}" && pwd)
run=${2:?Pass the persistent experiment directory}
mode=${3:-auto}
repo=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$run"
run=$(cd "$run" && pwd)
exec 9>"$run/.runner.lock"
flock -n 9 || { echo "A student experiment is already running" >&2; exit 1; }

python - "$run" "$repo/results/div2k-value-transfer.json" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import sys

run, protocol = map(Path, sys.argv[1:])
expected = json.loads(protocol.read_text())["archive_sha256"]
archive = run / "div2k-value-transfer-crops.npz"

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

if archive.is_file() and digest(archive) == expected:
    print("Reused the verified training crop pack")
    sys.exit(0)

incoming = run / "incoming"
manifest = json.loads((incoming / "upload-manifest.json").read_text())
if manifest["archive_sha256"] != expected:
    sys.exit("Upload manifest has a different training pack digest")
for name, ref in manifest["parts"].items():
    part = incoming / name
    if not part.is_file() or part.stat().st_size != ref["bytes"] or digest(part) != ref["sha256"]:
        sys.exit(f"Missing or invalid upload part: {name}")
temporary = archive.with_suffix(".tmp")
with temporary.open("wb") as dst:
    for name in sorted(manifest["parts"]):
        with (incoming / name).open("rb") as src:
            shutil.copyfileobj(src, dst)
if digest(temporary) != expected:
    sys.exit("Combined training pack checksum differs")
temporary.replace(archive)
print("Verified all training pack parts")
PY

set +u
source /usr/local/Ascend/cann/set_env.sh
set -u
npu-smi info >"$run/npu.txt"
if ! grep -q '910B4' "$run/npu.txt"; then
  echo "The registered experiment requires one Ascend 910B4" >&2
  exit 1
fi

args=("$workspace/prior" "$workspace/hat-l-whole-dec06/kit" "$repo/results/div2k-value-transfer.json"
      "$run/div2k-value-transfer-crops.npz" "$run")
while IFS= read -r -d '' hr_dir; do
  args+=(--data "$(dirname "$hr_dir")")
done < <(find "$HOME/work" -path "$HOME/work/lost+found" -prune -o -type d -name DIV2K_valid_HR -print0)
entry="$repo/train_drct_hat_value_transfer.py"
python -u "$entry" "${args[@]}" --mode inputs >"$run/inputs.json"
cat "$run/inputs.json"
if [[ $mode == inputs ]]; then
  exit 0
fi
if [[ $mode == auto ]]; then
  python -u "$entry" "${args[@]}" --mode smoke 2>&1 | tee -a "$run/smoke.log"
  mode=$(python -c 'import json,sys; print("train" if json.load(open(sys.argv[1]))["validation_missing"] else "run")' "$run/inputs.json")
fi
python -u "$entry" "${args[@]}" --mode "$mode" 2>&1 | tee -a "$run/$mode.log"
if [[ $mode == smoke ]]; then
  tar -czf "$run-smoke.tgz" -C "$run" npu.txt inputs.json smoke.log targets/smoke/smoke.json
  sha256sum "$run-smoke.tgz"
elif [[ $mode == run ]]; then
  tar -czf "$run-results.tgz" -C "$run" npu.txt inputs.json run.log targets/targets.json \
    targets/run/result.json targets/run/hr-training.json targets/run/hat-training.json \
    targets/run/hr-merged.npz targets/run/hat-merged.npz
  sha256sum "$run-results.tgz"
fi
