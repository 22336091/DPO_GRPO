#!/bin/bash
# Reuse one offline sample per seed and train a fresh DPO adapter for six epochs.
set -eu
cd "$(dirname "$0")/.."

gpus=0,1,2,3
if [[ ${1:-} == --gpus ]]; then
    gpus=${2:?Provide comma-separated GPU indices}
    shift 2
fi
if (( $# == 0 )); then
    set -- 42
fi

for seed in "$@"; do
    case "$seed" in
        42) base=main ;;
        43|44) base="main_seed$seed" ;;
        *) echo "Usage: bash scripts/dpo_6epochs.sh [--gpus 0,1,2,3] [42 43 44]" >&2; exit 2 ;;
    esac
    cfg="configs/$base.json"
    source_run="outputs/$base"
    out="outputs/dpo_6epochs_seed$seed"
    for path in sft/model pairs/pairs.jsonl grpo/groups.jsonl validation-sft/predictions.jsonl validation-grpo/predictions.jsonl; do
        if [[ ! -e "$source_run/$path" ]]; then
            echo "Missing main experiment artifact: $source_run/$path" >&2
            exit 1
        fi
    done
    python - "$cfg" "$source_run" "$seed" <<'PY'
import sys
from pathlib import Path
from src.common import read_json

config, root, seed = read_json(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
pairs = read_json(root / "pairs/metrics.json")
if config["seed"] != seed or config != read_json(root / "pairs/run.json")["config"]:
    raise ValueError(f"Configuration does not match the original sampling run in {root}")
if pairs.get("sampling_rounds", 1) != 1 or pairs["generated_answers"] != 4 * config["alignment_size"]:
    raise ValueError("Expected one round of four answers per alignment question")
print(f"Seed {seed}: reusing {pairs['pair_count']} pairs from {root} for 6 epochs")
PY

    python -m src --config "$cfg" dpo --gpus "$gpus" --sft "$source_run/sft/model" \
        --pairs "$source_run/pairs" --epochs 6 --validate-thirds --out "$out/dpo"
    python -m src --config "$cfg" evaluate --gpus "$gpus" --split validation --method dpo \
        --sft "$source_run/sft/model" --adapter "$out/dpo/adapter" --out "$out/validation-dpo"
    python -m src --config "$cfg" aggregate --pairs "$source_run/pairs" \
        --sft-run "$source_run/sft" --dpo-run "$out/dpo" --grpo-run "$source_run/grpo" \
        --sft-eval "$source_run/validation-sft" --dpo-eval "$out/validation-dpo" \
        --grpo-eval "$source_run/validation-grpo" --out "$out/validation-report"
    cat "$out/validation-report/dpo_validation.csv"
done
