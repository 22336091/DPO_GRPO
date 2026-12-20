#!/bin/sh
# Full SFT + matched alignment pools. Pass --gpus 0,1,2,3 or a single index.
set -eu
cd "$(dirname "$0")/.."
run="outputs/${RUN:-main}"
python -m src sft --out "$run/sft" "$@"
python -m src pairs --sft "$run/sft/model" --out "$run/pairs" "$@"
python -m src dpo --sft "$run/sft/model" --pairs "$run/pairs" --out "$run/dpo" "$@"
python -m src grpo --sft "$run/sft/model" --validate-thirds --out "$run/grpo" "$@"
