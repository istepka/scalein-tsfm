#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for model in ${1:-chronos2 moirai2 timesfm patchtst}; do
  for run in outputs/tsfm/"$model"/seed*; do
    uv run python -m src.scripts.run_tsfm_eval run_dir="$run" \
      checkpoint="$run/checkpoint_step500000.pt" \
      output_dir="outputs/eval/$model/${run##*/}"
  done
  uv run python -m src.scripts.collect_tsfm_eval --eval-root "outputs/eval/$model"
done
if [[ $# == 0 ]]; then
  uv run python -m src.plotting.scripts.plot_pretraining
fi
