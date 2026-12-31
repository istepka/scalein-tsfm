#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for config in config regime_switching regime_switching_swap; do
  for optimizer in sgd adam; do
    uv run python main.py --config-name="$config" device=cpu \
      train.optimizer="$optimizer" output_dir="outputs/synthetic/${config}_$optimizer"
  done
done
uv run python main.py --config-name=arcsinh_synthetic device=cpu \
  train.optimizer=adam output_dir=outputs/synthetic/arcsinh_synthetic_adam
for plot in arcsinh_convergence regime_switching_series regime_switching_convergence; do
  uv run python -m "src.plotting.scripts.plot_$plot"
done
