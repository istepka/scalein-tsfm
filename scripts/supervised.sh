#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for model in nhits nbeats patchtst tcn lstm; do
  for frequency in Y Q M W D H; do
    for condition in sit revin; do
      for seed in 0 1 2 3; do
        run="outputs/supervised/$model/$frequency/$condition/standard/seed$seed"
        uv run python -m src.training.supervised model="$model" frequency="$frequency" \
          condition="$condition" seed="$seed" output_dir="$run"
        uv run python -m src.training.evaluate_supervised --run-dir "$run" --device cuda
      done
    done
  done
done
for suite in m1 m3 tourism m4; do
  frequencies="Y Q M"
  if [[ "$suite" == m4 ]]; then
    frequencies="Y Q M W D H"
  fi
  for frequency in $frequencies; do
    for baseline in ets arima; do
      uv run python -m src.training.evaluate_supervised_baseline \
        --baseline "$baseline" --suite "$suite" --frequency "$frequency" \
        --shard-index 0 --num-shards 1 --workers "${WORKERS:-4}" \
        --output-dir outputs/supervised/baselines
    done
  done
done
uv run python -m src.scripts.supervised_results
