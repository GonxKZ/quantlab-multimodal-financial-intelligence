#!/usr/bin/env bash
# What a person would see on the invented market.
set -euo pipefail
export QUANTLAB_CONFIGS=src/quantlab/demo QUANTLAB_RUNS=/tmp/look/runs QUANTLAB_RESULTS=/tmp/look/results
mkdir -p /tmp/look
for part in reference.ewma reference.log_har; do
  for span in A B; do uv run --no-sync quantlab run "$part" --span "$span"; done
done
for span in A B; do
  time uv run --no-sync quantlab portfolio reference.average --span "$span" --assumptions configs/portfolio/default.toml
done
head -c 3000 /tmp/look/results/portfolio/B.json
