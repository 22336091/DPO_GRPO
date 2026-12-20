"""Run a Seed-42 GRPO learning-rate sweep (1e-5, 2e-5, 5e-5, 1e-4) at fixed 128/128 batch size."""
import argparse
import csv
import math
import statistics
import subprocess
import sys
from pathlib import Path

from scripts.grpo_decoupled import collect_updates, completed, write_csv
from src.common import read_json
from src.parallel import gpu_list

LR_CONFIGS = {
    "1e-5": (1e-5, Path("configs/grpo_lr1e5.json")),
    "2e-5": (2e-5, Path("configs/grpo_lr2e5.json")),
    "5e-5": (5e-5, Path("configs/grpo_lr5e5.json")),
    "1e-4": (1e-4, Path("configs/grpo_lr1e4.json")),
}


def verify_config(cfg, main_cfg, expected_lr):
    if cfg["seed"] != 42:
        raise ValueError(f"Expected seed 42 in config, got {cfg['seed']}")
    if not math.isclose(cfg["grpo"]["learning_rate"], expected_lr, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Expected grpo.learning_rate == {expected_lr}, got {cfg['grpo']['learning_rate']}")
    if cfg["grpo"]["target_global_batch_size"] != 128 or cfg["grpo_generation_questions_per_batch"] != 8:
        raise ValueError("Expected GRPO sampling and training global batch size of 128 (8 questions/GPU on 4 GPUs)")
    baseline = {**main_cfg, "grpo": {**main_cfg["grpo"], "learning_rate": cfg["grpo"]["learning_rate"]}}
    if cfg != baseline:
        raise ValueError("Sweep config differs from configs/main.json outside grpo.learning_rate")


def summarize_split(root, base, split):
    candidates = [("5e-6", base)] + [(label, root / label) for label in LR_CONFIGS]
    summary = []
    for label, run in candidates:
        report = run / f"{split}-report/results.csv"
        if not report.exists():
            continue
        with report.open(encoding="utf-8") as stream:
            result = next(row for row in csv.DictReader(stream) if row["method"] == "grpo")
        metrics, groups, updates = collect_updates(run)
        write_csv(root / f"{label}_updates.csv", updates)
        run_cfg = read_json(run / "grpo/run.json")["config"]
        batch = metrics["global_batch_size"]
        gen_batch = metrics.get("generation_batch_size", batch)
        rollouts = metrics.get("rollout_count", math.ceil(metrics["generated_answers"] / gen_batch))
        mixed = sum(row["mixed"] for row in updates)
        grad_norms = [row["grad_norm"] for row in updates]
        summary.append(dict(
            lr_label=label,
            learning_rate=run_cfg["grpo"]["learning_rate"],
            generation_batch_size=gen_batch,
            global_batch_size=batch,
            rollout_count=rollouts,
            **result,
            rollout_wall_seconds=metrics.get("rollout_scoring_reference_wall_seconds"),
            mixed_group_rate=mixed / len(groups),
            zero_advantage_updates=sum(row["zero_advantage"] for row in updates),
            final_kl=updates[-1]["kl"],
            max_kl=max(row["kl"] for row in updates),
            mean_grad_norm=statistics.mean(grad_norms),
            max_grad_norm=max(grad_norms),
            clipped_grad_steps=sum(norm >= 1.0 for norm in grad_norms),
        ))
    if summary:
        target = root / f"comparison_{split}.csv"
        write_csv(target, summary)
        return target
    return None


def run_lr(root, base, main_cfg, label, gpus, allow_test):
    expected_lr, cfg_path = LR_CONFIGS[label]
    cfg = read_json(cfg_path)
    verify_config(cfg, main_cfg, expected_lr)

    out = root / label
    out.mkdir(exist_ok=True)
    command = [sys.executable, "-m", "src", "--config", cfg_path]
    shared = ["--gpus", gpus, "--sft", base / "sft/model"]
    print(f"GRPO LR sweep seed=42: lr={label} (128/128, config={cfg_path})", flush=True)

    if not completed(out, "grpo"):
        subprocess.run(
            [*command, "grpo", *shared, "--epochs", "1", "--validate-thirds", "--out", out / "grpo"],
            check=True,
        )
    else:
        print(f"LR {label}: grpo training already completed, skipping")

    if not completed(out, "validation-grpo"):
        subprocess.run(
            [*command, "evaluate", *shared, "--method", "grpo", "--split", "validation",
             "--adapter", out / "grpo/adapter", "--out", out / "validation-grpo"],
            check=True,
        )
    if not completed(out, "validation-report"):
        subprocess.run(
            [*command, "aggregate", "--pairs", base / "pairs", "--sft-run", base / "sft",
             "--dpo-run", base / "dpo", "--grpo-run", out / "grpo",
             "--sft-eval", base / "validation-sft", "--dpo-eval", base / "validation-dpo",
             "--grpo-eval", out / "validation-grpo", "--out", out / "validation-report"],
            check=True,
        )

    if allow_test:
        if not completed(out, "test-grpo"):
            subprocess.run(
                [*command, "evaluate", *shared, "--method", "grpo", "--split", "test", "--allow-test",
                 "--adapter", out / "grpo/adapter", "--out", out / "test-grpo"],
                check=True,
            )
        if not completed(out, "test-report"):
            subprocess.run(
                [*command, "aggregate", "--pairs", base / "pairs", "--sft-run", base / "sft",
                 "--dpo-run", base / "dpo", "--grpo-run", out / "grpo",
                 "--sft-eval", base / "test-sft", "--dpo-eval", base / "test-dpo",
                 "--grpo-eval", out / "test-grpo", "--out", out / "test-report"],
                check=True,
            )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lrs", nargs="+", choices=list(LR_CONFIGS), default=list(LR_CONFIGS))
    cli.add_argument("--gpus", type=gpu_list, default="0,1,2,3")
    cli.add_argument("--allow-test", action="store_true", help="Also evaluate frozen official test split")
    cli.add_argument("--report-only", action="store_true", help="Rebuild tables from completed runs")
    args = cli.parse_args()
    if not args.report_only and len(args.gpus.split(",")) != 4:
        cli.error("Use 4 GPUs so grpo_generation_questions_per_batch=8 yields generation_batch_size=128")

    base = Path("outputs/main")
    root = Path("outputs/grpo_lr_sweep_seed42")
    main_cfg = read_json(base / "grpo/run.json")["config"]
    if main_cfg["seed"] != 42 or main_cfg["num_generations"] != 4:
        cli.error("Expected seed 42 and four completions per question in outputs/main")

    root.mkdir(exist_ok=True)
    if not args.report_only:
        for label in args.lrs:
            run_lr(root, base, main_cfg, label, args.gpus, args.allow_test)
            summarize_split(root, base, "validation")
            if args.allow_test:
                summarize_split(root, base, "test")

    val_table = summarize_split(root, base, "validation")
    if val_table:
        print("=== Validation LR sweep comparison (seed 42) ===")
        print(val_table.read_text(encoding="utf-8"))
    test_table = summarize_split(root, base, "test")
    if test_table:
        print("=== Test LR sweep comparison (seed 42) ===")
        print(test_table.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
