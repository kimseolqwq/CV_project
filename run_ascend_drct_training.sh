#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if [[ -r /usr/local/Ascend/cann/set_env.sh ]]; then
  source /usr/local/Ascend/cann/set_env.sh
fi
sha256sum -c SHA256SUMS
out=$(mktemp -d "$PWD/training-XXXXXXXX")
python export_drct_student.py teacher.ckpt "$out/11.ckpt" --drop 4
for groups in 11 12; do
  source_ckpt=teacher.ckpt
  if [[ "$groups" == 11 ]]; then source_ckpt="$out/11.ckpt"; fi
  python finetune_drct.py stream/data "$source_ckpt" "$out/depth-$groups" --device Ascend --groups "$groups" --seed 23 --patch 32 --batch 4 --steps 256 --every 64 --stream stream --validation-grid five
  selected=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_step"])' "$out/depth-$groups/result.json")
  selected_ckpt="$source_ckpt"
  if [[ "$selected" != 0 ]]; then selected_ckpt="$out/depth-$groups/step-$selected.ckpt"; fi
  python benchmark_drct_images.py data "$selected_ckpt" "$out/depth-$groups/whole-images.json" --groups "$groups" --device Ascend --warmup 1 --passes 1
done
(cd "$out" && tar czf paired-training.tar.gz depth-11 depth-12)
echo "$out/paired-training.tar.gz"
