#!/usr/bin/env bash
# Run every experiment in docs/ubuntu-experiments.md. Safe to rerun: finished work is skipped.
# JOBS=3 (default) spreads jobs over GPUs 1 and 0. JOBS=1 uses GPU 1 only.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID
EPOCHS=15
mkdir -p runs/logs
exec 9> runs/logs/.lock
flock -n 9 || { echo 'Already running.'; exit 1; }

train_one() {  # model train_set seed [flag]
  local model=$1 set=$2 seed=$3 flag=${4:-} suffix=""
  [[ $flag == --from-scratch ]] && suffix=-scratch
  [[ $flag == --attention-gates ]] && suffix=-gated
  local name=$model-$set-seed$seed$suffix
  local dir=runs/$name
  if [[ -f $dir/history.csv ]]; then
    (( $(wc -l < "$dir/history.csv") == EPOCHS + 1 )) && return 0
    mv "$dir" "$dir.partial-$(date +%s)"  # the trainer cannot resume
  fi
  echo "$(date '+%F %T') start $name"
  CUDA_VISIBLE_DEVICES=$((1 - SLOT % 2)) python "train_$model.py" --device cuda --epochs $EPOCHS \
    --train-set "$set" --seed "$seed" $flag > "runs/logs/$name.log" 2>&1
  echo "$(date '+%F %T') exit $? $name"
}
export -f train_one
export EPOCHS

train_all() { xargs -P "${JOBS:-3}" --process-slot-var=SLOT -I{} bash -c 'train_one {}'; }

# Evaluate one at a time, with no training running, so the FPS values are comparable.
evaluate_all() {  # train_set
  local checkpoint dir model steps
  for checkpoint in runs/*-"$1"-seed4[234]{,-scratch,-gated}/best.pt; do
    [[ -f $checkpoint ]] || continue
    dir=${checkpoint%/best.pt}
    model=$(basename "$dir"); model=${model%%-*}
    if [[ $model == diffusion ]]; then
      for steps in 5 10 20 50; do
        [[ -f $dir/test_per_image_ddim$steps.csv ]] || CUDA_VISIBLE_DEVICES=1 python train_diffusion.py \
          --device cuda --evaluate "$checkpoint" --ddim-steps $steps --sample-seed 42
      done
    else
      [[ -f $dir/test_per_image.csv ]] || CUDA_VISIBLE_DEVICES=1 python "train_$model.py" \
        --device cuda --evaluate "$checkpoint"
    fi
  done > "runs/logs/evaluate-$1.log" 2>&1
  echo "$(date '+%F %T') evaluated $1"
}

standard() { for s in 42 43 44; do for m in unet densedepth fastdepth glpdepth diffusion; do echo "$m $1 $s"; done; done; }
ablations() {
  for s in 42 43 44; do
    for m in densedepth fastdepth glpdepth; do echo "$m labeled $s --from-scratch"; done
    for m in densedepth glpdepth; do echo "$m labeled $s --attention-gates"; done
  done
}

{ standard labeled; ablations; } | train_all
evaluate_all labeled
python scripts/summarize_runs.py
standard 50k | train_all
evaluate_all 50k
python scripts/summarize_runs.py
