#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for pair in {1..15}; do
  for side in a b; do
    assignment=$(uv run python -m src.scripts.permutation_schedule \
      --pair-index "$pair" --arm "$side")
    for setup in normalized original_lr_adjusted; do
      printf -v run 'outputs/scale_swap/%s/pair_%02d_%s' "$setup" "$pair" "$side"
      uv run python main.py --config-name=scale_swap device=cuda \
        setups="[$setup]" output_dir="$run" data.scale_assignment="$assignment"
    done
  done
done
uv run python -m src.plotting.scripts.reproducibility.real_scale_swap.aggregate_permutation_campaign \
  --campaign-root outputs/scale_swap/original_lr_adjusted \
  --normalized-campaign-root outputs/scale_swap/normalized \
  --output-dir outputs/scale_swap
