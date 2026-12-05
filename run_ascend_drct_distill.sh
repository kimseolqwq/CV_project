#!/usr/bin/env bash
# Run inside the extracted distillation kit on a single Ascend card.
set -eo pipefail
cd "$(dirname "$0")"
if [[ -r /usr/local/Ascend/cann/set_env.sh ]]; then source /usr/local/Ascend/cann/set_env.sh; fi
sha256sum --quiet -c SHA256SUMS
export PYTHONUNBUFFERED=1
out=$(mktemp -d "$PWD/distill-XXXXXXXX")
echo "Experiment directory $out"
steps=96
python export_drct_student.py teacher.ckpt "$out/student.ckpt" --drop 4
python cache_drct_targets.py stream teacher.ckpt "$out/targets" --steps "$steps" --device Ascend
for arm in hr single four; do
  options=()
  if [[ "$arm" != hr ]]; then options=(--target-cache "$out/targets" --teacher-views "$arm"); fi
  python finetune_drct.py stream/data "$out/student.ckpt" "$out/$arm" \
    --groups 11 --steps "$steps" --every "$steps" --stream stream --batch 4 --patch 32 \
    --lr 0.00001 --seed 23 --device Ascend --keep-final "${options[@]}"
done
for arm in teacher student hr single four; do
  checkpoint="$out/$arm/step-$steps.ckpt"
  groups=11
  if [[ "$arm" == teacher ]]; then checkpoint=teacher.ckpt; groups=12; fi
  if [[ "$arm" == student ]]; then checkpoint="$out/student.ckpt"; fi
  for id in 804 816 828 840 852 876 888 900; do
    python benchmark_drct_images.py validation "$checkpoint" "$out/$arm-$id.json" \
      --groups "$groups" --device Ascend --warmup 0 --passes 1 --ids "$id"
  done
done
echo "DISTILLATION AND EVALUATION COMPLETE"
