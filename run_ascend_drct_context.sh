#!/usr/bin/env bash
# Reuse an existing small teacher cache when present or generate it on the same card.
set -eo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then echo "usage: $0 ORIGINAL_KIT CONTEXT_STREAM NEW_OUTPUT [REFERENCE_CACHE]" >&2; exit 2; fi
scripts=$(cd "$(dirname "$0")" && pwd)
kit=$(cd "$1" && pwd)
context=$(cd "$2" && pwd)
mkdir "$3"
out=$(cd "$3" && pwd)
reference="$out/small-targets"
if [[ $# == 4 ]]; then reference=$(cd "$4" && pwd); fi
if [[ -r /usr/local/Ascend/cann/set_env.sh ]]; then source /usr/local/Ascend/cann/set_env.sh; fi
export PYTHONUNBUFFERED=1
cd "$scripts"
if [[ $# == 3 ]]; then
    python cache_drct_targets.py "$kit/stream" "$kit/teacher.ckpt" "$reference" --steps 96 --device Ascend
fi
python - "$reference/manifest.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
if m['steps'] != 96 or m.get('device') != 'Ascend' or m.get('target_definition'):
    raise ValueError('expected the original 96-batch Ascend four-view targets')
PY
python export_drct_student.py "$kit/teacher.ckpt" "$out/student.ckpt" --drop 4
python prepare_drct_context.py targets "$context" "$reference" "$kit/teacher.ckpt" "$out/context-targets" --device Ascend
for arm in small wide; do
    targets="$reference"
    if [[ "$arm" == wide ]]; then targets="$out/context-targets"; fi
    python finetune_drct.py "$kit/stream/data" "$out/student.ckpt" "$out/$arm" \
        --groups 11 --steps 96 --every 96 --stream "$kit/stream" --batch 4 --patch 32 \
        --lr 0.00001 --seed 23 --device Ascend --keep-final --target-cache "$targets" --teacher-views four
done
for id in 804 816 828 840 852 876 888 900; do
    python score_drct_context_models.py "$kit" "$out" "$id"
done
