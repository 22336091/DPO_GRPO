for seed in 43 44; do
    cfg="configs/main_seed${seed}.json"
    base="outputs/main_seed${seed}"
    out="outputs/budget_dpo_seed${seed}"

    echo "========== DPO-C Seed $seed =========="

    # 1. 六轮离线采样
    python -m src --config "$cfg" pairs \
        --gpus 0,1,2,3 \
        --sft "$base/sft/model" \
        --rounds 6 \
        --out "$out/pairs"

    # 2. DPO训练1个epoch，期间执行两次验证
    python -m src --config "$cfg" dpo \
        --gpus 0,1,2,3 \
        --sft "$base/sft/model" \
        --pairs "$out/pairs" \
        --epochs 1 \
        --validate-thirds \
        --out "$out/dpo"

    # 3. 最终验证集评测
    python -m src --config "$cfg" evaluate \
        --gpus 0,1,2,3 \
        --split validation \
        --method dpo \
        --sft "$base/sft/model" \
        --adapter "$out/dpo/adapter" \
        --out "$out/validation-dpo"

    # 4. 汇总结果
    python -m src --config "$cfg" aggregate \
        --pairs "$out/pairs" \
        --sft-run "$base/sft" \
        --dpo-run "$out/dpo" \
        --grpo-run "$base/grpo" \
        --sft-eval "$base/validation-sft" \
        --dpo-eval "$out/validation-dpo" \
        --grpo-eval "$base/validation-grpo" \
        --out "$out/validation-report"

    echo "========== Seed $seed completed =========="
    cat "$out/validation-report/dpo_validation.csv"
done
