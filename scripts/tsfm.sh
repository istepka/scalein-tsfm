#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for model in ${1:-chronos2 moirai2 timesfm patchtst}; do
  steps=500000
  original=${model}_original
  case "$model" in
    timesfm) original=timesfm_native_original ;;
    moment) steps=60000 ;;
  esac
  for seed in ${2:-0 1 2 3}; do
    conditions=("${model}_normalized" "$original")
    if [[ $# == 3 ]]; then
      conditions=("$3")
    fi
    for condition in "${conditions[@]}"; do
      run="outputs/tsfm/$model/seed${seed}_${condition}_natural"
      resume=null
      if [[ $# == 3 ]]; then
        resume="$run/checkpoint_latest.pt"
      fi
      uv run python -m src.training.tsfm --config-name="tsfm_$model" \
        device=cuda seed="$seed" train.schedule_seed="$seed" \
        train.steps="$steps" train.resume_from="$resume" \
        condition="$condition" output_dir="$run"
    done
  done
done
