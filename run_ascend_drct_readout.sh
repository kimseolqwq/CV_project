#!/usr/bin/env bash
# The kit includes the two readout scripts and independent validation data.
set -eo pipefail
work=$(pwd)
kit="$work/drct-distill-kit"
input="$work/readout-kit"
previous=${1:?Pass the previous distillation run directory containing targets/manifest.json}
cd "$input"
sha256sum -c SHA256SUMS --quiet
if [[ -r /usr/local/Ascend/cann/set_env.sh ]]; then source /usr/local/Ascend/cann/set_env.sh; fi
export PYTHONPATH="$kit${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1
out=$(mktemp -d "$work/readout-XXXXXXXX")
echo "$out" > "$work/readout-directory.txt"
python fit_drct_readout.py "$kit/stream" "$kit/teacher.ckpt" "$previous/targets" "$out/fit" --device Ascend --fit-batches 80
for n in 804 816 828 840 852 876 888 900 805 817 829 841 853 865 877 889; do
  data="$kit/validation"
  if [[ -f "$input/validation/DIV2K_valid_HR/0$n.png" ]]; then data="$input/validation"; fi
  python evaluate_drct_readout.py "$kit/teacher.ckpt" "$out/fit" --device Ascend score "$data" "$out/image-$n.json" --ids "$n"
done
python evaluate_drct_readout.py "$kit/teacher.ckpt" "$out/fit" --device Ascend export four "$out/deployment.ckpt"
python "$kit/benchmark_drct_images.py" "$kit/validation" "$out/deployment.ckpt" "$out/deployment-804.json" --groups 12 --device Ascend --ids 804 --warmup 1 --passes 3
python - "$out" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
a=json.loads((p/'image-804.json').read_text())['rows']['0804']['four']
b=json.loads((p/'deployment-804.json').read_text())['images']['0804']
assert a == [b['psnr'],b['ssim']],(a,b)
PY
mkdir -p "$out/previous-timing"
for file in "$previous"/timing-*.json; do
  if [[ -f "$file" && $(basename "$file") != timing-teacher-804.json ]]; then cp "$file" "$out/previous-timing/"; fi
done
(cd "$out" && tar -czf "$work/readout-finished.partial" fit image-*.json deployment-804.json previous-timing)
sum=$(sha256sum "$work/readout-finished.partial" | cut -d' ' -f1)
mv "$work/readout-finished.partial" "$work/readout-final-$sum.tgz"
echo READOUT_COMPLETE
