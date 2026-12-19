GPUS=0,1,2,3

for seed in 42 43 44; do

    if [ "$seed" = "42" ]; then
        base="outputs/main"
        cfg="configs/main.json"
        budget="outputs/budget_dpo"
    else
        base="outputs/main_seed${seed}"
        cfg="configs/main_seed${seed}.json"
        budget="outputs/budget_dpo_seed${seed}"
    fi

    echo "========== Seed $seed =========="

    # DPO-B 和 DPO-C
    for variant in B C; do

        if [ "$variant" = "B" ]; then
            out="outputs/dpo_6epochs_seed${seed}"
            pairs="$base/pairs"
        else
            out="$budget"
            pairs="$out/pairs"
        fi

        echo "===== DPO-$variant Seed $seed ====="

        python -m src --config "$cfg" evaluate \
            --gpus "$GPUS" \
            --split test \
            --allow-test \
            --method dpo \
            --sft "$base/sft/model" \
            --adapter "$out/dpo/adapter" \
            --out "$out/test-dpo"

        python -m src --config "$cfg" aggregate \
            --pairs "$pairs" \
            --sft-run "$base/sft" \
            --dpo-run "$out/dpo" \
            --grpo-run "$base/grpo" \
            --sft-eval "$base/test-sft" \
            --dpo-eval "$out/test-dpo" \
            --grpo-eval "$base/test-grpo" \
            --out "$out/test-report"

        cat "$out/test-report/results.csv"

    done

    # GRPO-B、C、D
    for variant in B C D; do

        out="outputs/grpo_ablation_seed${seed}/${variant}"

        echo "===== GRPO-$variant Seed $seed ====="

        python -m src --config "$out/config.json" evaluate \
            --gpus "$GPUS" \
            --split test \
            --allow-test \
            --method grpo \
            --sft "$base/sft/model" \
            --adapter "$out/grpo/adapter" \
            --out "$out/test-grpo"

        python -m src --config "$out/config.json" aggregate \
            --pairs "$base/pairs" \
            --sft-run "$base/sft" \
            --dpo-run "$base/dpo" \
            --grpo-run "$out/grpo" \
            --sft-eval "$base/test-sft" \
            --dpo-eval "$base/test-dpo" \
            --grpo-eval "$out/test-grpo" \
            --out "$out/test-report"

        cat "$out/test-report/results.csv"

    done

    echo "========== Seed $seed completed =========="

done

echo "All 15 test evaluations completed."