#!/usr/bin/env bash
# Run from the supplemental archive next to the already extracted, verified kit.
set -eo pipefail
cd "$(dirname "$0")"
if [[ -r /usr/local/Ascend/cann/set_env.sh ]]; then source /usr/local/Ascend/cann/set_env.sh; fi
kit=$(cd ../kit && pwd)
(cd "$kit" && sha256sum -c SHA256SUMS --quiet)
sha256sum -c overlay.sha256 --quiet
export PYTHONPATH="$kit${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
out=$(mktemp -d "$PWD/paired-XXXXXXXX")
echo "Output directory $out"
fit() {
  python finetune_drct.py "$kit/stream/data" "$kit/teacher.ckpt" "$out/$1" \
    --groups 12 --batch 4 --patch 32 --seed 23 --lr 0.000001 --device Ascend \
    --steps "$2" --every "$2" --stream "$kit/stream" --validation-grid "$3" --y-mse-weight "$4" --keep-final
}
fit calibration 4 center 0
steps=$(python - "$out/calibration/result.json" <<'PY'
import json, math, statistics, sys
r = json.load(open(sys.argv[1]))
assert r["device"] == "Ascend" and len(r["loss"]) == 4
seconds = statistics.median(x[2] for x in r["loss"][1:])
assert seconds > 0 and math.isfinite(seconds)
# Reserve 20 minutes of steady-state training time for the two arms combined.
steps = min(256, 8 * int(1200 / (2 * seconds * 8)))
if steps < 8:
    sys.exit("Measured throughput leaves insufficient time for two equal arms")
print(steps)
PY
)
echo "Fixed training steps per arm: $steps"
for arm in rgb y10; do
  weight=0
  if [[ "$arm" == y10 ]]; then weight=10; fi
  fit "$arm" "$steps" five "$weight"
done
for n in 823 814 837 850 864 885 897 848; do
  for arm in baseline rgb y10; do
    ckpt="$kit/teacher.ckpt"
    if [[ "$arm" != baseline ]]; then ckpt="$out/$arm/step-$steps.ckpt"; fi
    python "$kit/benchmark_drct_images.py" data "$ckpt" "$out/$arm-$n.json" \
      --groups 12 --device Ascend --warmup 0 --passes 1 --ids "$n"
  done
done
