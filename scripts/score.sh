#!/bin/sh
# Recompute the table from the original predictions, without a GPU.
set -eu
cd "$(dirname "$0")/.."
run="outputs/${RUN:-main}"
split=${1:-validation}
case "$split" in
    validation|test) ;;
    *) echo "Usage: $0 [validation|test] [new-report-directory]" >&2; exit 2 ;;
esac
python -m src aggregate --pairs "$run/pairs" \
    --sft-run "$run/sft" --dpo-run "$run/dpo" --grpo-run "$run/grpo" \
    --sft-eval "$run/$split-sft" --dpo-eval "$run/$split-dpo" --grpo-eval "$run/$split-grpo" \
    --out "${2:-$run/$split-report}"
