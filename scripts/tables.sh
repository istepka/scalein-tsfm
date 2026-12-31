#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

baseline=seasonal_naive
uv run python -m src.scripts.run_baseline_eval --baseline "$baseline" \
    --output-dir "outputs/baselines/$baseline"
models=()
for model in chronos2 moirai2 timesfm patchtst; do
  models+=("$model=outputs/eval/$model")
done
uv run python -m src.scripts.render_paper_tables --in-domain "${models[@]}" \
  --baselines outputs/baselines --output-dir outputs/tables
uv run python -m src.scripts.render_mae_rmse_table --eval "${models[@]}" \
  --output-dir outputs/tables
