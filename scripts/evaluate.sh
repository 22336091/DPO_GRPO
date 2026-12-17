#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
run="outputs/${RUN:-main}"
split=validation
if [ "${1:-}" = "--allow-test" ]; then
    split=test
    shift
    set -- --allow-test "$@"
fi
python -m src evaluate --split "$split" --method sft --sft "$run/sft/model" \
    --out "$run/$split-sft" "$@"
for method in dpo grpo; do
    python -m src evaluate --split "$split" --method "$method" --sft "$run/sft/model" \
        --adapter "$run/$method/adapter" --out "$run/$split-$method" "$@"
done
