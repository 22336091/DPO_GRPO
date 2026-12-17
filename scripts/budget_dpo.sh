#!/bin/sh
# Reuse the main SFT and GRPO. Never launch a test-set evaluation here.
set -eu
cd "$(dirname "$0")/.."
base="outputs/${BASE_RUN:-main}"
run="outputs/${BUDGET_RUN:-budget_dpo}"
for path in sft/model grpo/metrics.json validation-sft/predictions.jsonl validation-grpo/predictions.jsonl; do
    if [ ! -e "$base/$path" ]; then
        echo "Missing main experiment artifact: $base/$path" >&2
        exit 1
    fi
done
python -m src pairs --sft "$base/sft/model" --rounds 6 --out "$run/pairs" "$@"
python -m src dpo --sft "$base/sft/model" --pairs "$run/pairs" --validate-thirds --out "$run/dpo" "$@"
python -m src evaluate --split validation --method dpo --sft "$base/sft/model" \
    --adapter "$run/dpo/adapter" --out "$run/validation-dpo" "$@"
python -m src aggregate --pairs "$run/pairs" --sft-run "$base/sft" --dpo-run "$run/dpo" \
    --grpo-run "$base/grpo" --sft-eval "$base/validation-sft" --dpo-eval "$run/validation-dpo" \
    --grpo-eval "$base/validation-grpo" --out "$run/validation-report"
