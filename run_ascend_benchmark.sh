#!/usr/bin/env bash
# Run from the unpacked benchmark bundle in the MindSpore environment.
set -e
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    source /usr/local/Ascend/cann/set_env.sh
fi
set -u -o pipefail
py=${PYTHON:-python}
out=$(mktemp -d "$PWD/results.XXXXXX")
echo "Results directory: $out"
if command -v npu-smi > /dev/null; then
    npu-smi info > "$out/npu-info.txt"
fi
for model in baseline fusion capacity-control drct-l; do
    "$py" -u benchmark_inference.py "weights/$model.ckpt" "$out/$model.json" \
        --device Ascend --model "$model" --reference "cpu-probes/$model.npy" \
        --warmup 10 --repeats 30
done
"$py" -m zipfile -c "$out.zip" "$out"
echo "Saved $out.zip"
