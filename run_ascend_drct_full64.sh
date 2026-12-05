#!/usr/bin/env bash
# Matched single-/four-view supervision on a full-depth 64x64 student, folded for deployment.
set -eo pipefail
if [[ $# != 4 ]]; then
    echo "usage: $0 STREAM ORIGINAL_CKPT VALIDATION NEW_OUTPUT" >&2
    exit 2
fi
scripts=$(cd "$(dirname "$0")" && pwd)
stream=$(cd "$1" && pwd)
teacher=$(python -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$2")
validation=$(cd "$3" && pwd)
python - "$stream/stream.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    m = json.load(f)
if (m['patch'], m['batch'], m['steps'], m['seed']) != (64, 1, 96, 23):
    raise ValueError("expected the fixed 96-step full-depth experiment stream")
PY
mkdir "$4"
out=$(cd "$4" && pwd)
if [[ -r /usr/local/Ascend/cann/set_env.sh ]]; then
    source /usr/local/Ascend/cann/set_env.sh
fi
export PYTHONUNBUFFERED=1
cd "$scripts"
python cache_drct_targets.py "$stream" "$teacher" "$out/targets" --steps 96 --device Ascend
for arm in single four; do
    python finetune_drct.py "$stream/data" "$teacher" "$out/$arm" --groups 12 --steps 96 --every 96 \
        --batch 1 --patch 64 --lr 1e-6 --seed 23 --stream "$stream" --target-cache "$out/targets" \
        --teacher-views "$arm" --device Ascend --keep-final
    python fold_drct_projections.py "$out/$arm/step-96.ckpt" "$out/$arm/folded.ckpt"
done
python fold_drct_projections.py "$teacher" "$out/original-folded.ckpt"
for id in 804 816 828 840 852 876 888 900; do
    python score_drct_context_models.py "$validation" "$out" "$id" --full64
done
