"""Run a main DPO learning-rate sweep (1e-5, 2e-5, 5e-5, 1e-4) reusing outputs/main*/pairs."""
import argparse
import csv
import math
import statistics
import subprocess
import sys
from pathlib import Path

from src.common import read_json, read_rows
from src.parallel import gpu_list

LR_SPECS = {
    "1e-5": (1e-5, "1e5"),
    "2e-5": (2e-5, "2e5"),
    "5e-5": (5e-5, "5e5"),
    "1e-4": (1e-4, "1e4"),
}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def log_dir(run):
    return Path("logs") / run.relative_to("outputs")


def completed(run, stage):
    return (log_dir(run) / stage / "summary.json").exists()


def base_dir(seed):
    return Path("outputs/main") if seed == 42 else Path(f"outputs/main_seed{seed}")


def main_config_path(seed):
    return Path("configs/main.json") if seed == 42 else Path(f"configs/main_seed{seed}.json")


def lr_config_path(label, seed):
    tag = LR_SPECS[label][1]
    suffix = "" if seed == 42 else f"_seed{seed}"
    return Path(f"configs/dpo_lr{tag}{suffix}.json")


def verify_config(cfg, main_cfg, seed, expected_lr):
    if cfg["seed"] != seed:
        raise ValueError(f"Expected seed {seed} in config, got {cfg['seed']}")
    if not math.isclose(cfg["dpo"]["learning_rate"], expected_lr, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Expected dpo.learning_rate == {expected_lr}, got {cfg['dpo']['learning_rate']}")
    if cfg["dpo"]["target_global_batch_size"] != 16:
        raise ValueError(f"Expected dpo.target_global_batch_size == 16, got {cfg['dpo']['target_global_batch_size']}")
    baseline = {**main_cfg, "dpo": {**main_cfg["dpo"], "learning_rate": cfg["dpo"]["learning_rate"]}}
    if cfg != baseline:
        raise ValueError(f"Sweep config differs from {main_config_path(seed)} outside dpo.learning_rate")


def collect_dpo_updates(run):
    metrics = read_json(run / "dpo/metrics.json")
    rows = [row for row in read_rows(log_dir(run) / "dpo/train.jsonl") if "loss" in row]
    if len(rows) != metrics["optimizer_steps"]:
        raise ValueError(f"Unexpected DPO logged steps in {run}: {len(rows)} != {metrics['optimizer_steps']}")
    updates = [
        dict(
            step=row["step"],
            loss=row["loss"],
            grad_norm=row["grad_norm"],
            learning_rate=row["learning_rate"],
            rewards_chosen=row.get("rewards/chosen"),
            rewards_rejected=row.get("rewards/rejected"),
            rewards_margins=row.get("rewards/margins"),
            rewards_accuracies=row.get("rewards/accuracies"),
            logps_chosen=row.get("logps/chosen"),
            logps_rejected=row.get("logps/rejected"),
        )
        for row in rows
    ]
    return metrics, updates


def summarize_split(root, base, split):
    candidates = [("5e-6", base)] + [(label, root / label) for label in LR_SPECS]
    summary = []
    for label, run in candidates:
        report = run / f"{split}-report/results.csv"
        if not report.exists():
            continue
        with report.open(encoding="utf-8") as stream:
            result = next(row for row in csv.DictReader(stream) if row["method"] == "dpo")
        metrics, updates = collect_dpo_updates(run)
        write_csv(root / f"{label}_updates.csv", updates)
        run_cfg = read_json(run / "dpo/run.json")["config"]
        grad_norms = [row["grad_norm"] for row in updates]
        tail = updates[-min(10, len(updates)):]
        summary.append(dict(
            lr_label=label,
            learning_rate=run_cfg["dpo"]["learning_rate"],
            global_batch_size=metrics["global_batch_size"],
            pair_count=metrics["pair_count"],
            **result,
            dpo_optimization_seconds=metrics["phases"]["optimization"]["wall_seconds"],
            first_loss=updates[0]["loss"],
            last10_mean_loss=statistics.mean(row["loss"] for row in tail),
            min_loss=min(row["loss"] for row in updates),
            last10_reward_margin=statistics.mean(row["rewards_margins"] for row in tail),
            last10_reward_accuracy=statistics.mean(row["rewards_accuracies"] for row in tail),
            last10_logp_chosen=statistics.mean(row["logps_chosen"] for row in tail),
            last10_logp_rejected=statistics.mean(row["logps_rejected"] for row in tail),
            mean_grad_norm=statistics.mean(grad_norms),
            max_grad_norm=max(grad_norms),
            clipped_grad_steps=sum(norm >= 1.0 for norm in grad_norms),
        ))
    if summary:
        target = root / f"comparison_{split}.csv"
        write_csv(target, summary)
        return target
    return None


def run_lr(root, base, main_cfg, seed, label, gpus, allow_test):
    expected_lr = LR_SPECS[label][0]
    cfg_path = lr_config_path(label, seed)
    cfg = read_json(cfg_path)
    verify_config(cfg, main_cfg, seed, expected_lr)

    out = root / label
    out.mkdir(exist_ok=True)
    command = [sys.executable, "-m", "src", "--config", cfg_path]
    shared = ["--gpus", gpus, "--sft", base / "sft/model"]
    print(f"DPO LR sweep seed={seed}: lr={label} (1 round, 1 epoch, bs=16, config={cfg_path})", flush=True)

    if not completed(out, "dpo"):
        subprocess.run(
            [*command, "dpo", *shared, "--pairs", base / "pairs", "--epochs", "1",
             "--validate-thirds", "--out", out / "dpo"],
            check=True,
        )
    else:
        print(f"Seed {seed} LR {label}: dpo training already completed, skipping")

    if not completed(out, "validation-dpo"):
        subprocess.run(
            [*command, "evaluate", *shared, "--method", "dpo", "--split", "validation",
             "--adapter", out / "dpo/adapter", "--out", out / "validation-dpo"],
            check=True,
        )
    if not completed(out, "validation-report"):
        subprocess.run(
            [*command, "aggregate", "--pairs", base / "pairs", "--sft-run", base / "sft",
             "--dpo-run", out / "dpo", "--grpo-run", base / "grpo",
             "--sft-eval", base / "validation-sft", "--dpo-eval", out / "validation-dpo",
             "--grpo-eval", base / "validation-grpo", "--out", out / "validation-report"],
            check=True,
        )

    if allow_test:
        if not completed(out, "test-dpo"):
            subprocess.run(
                [*command, "evaluate", *shared, "--method", "dpo", "--split", "test", "--allow-test",
                 "--adapter", out / "dpo/adapter", "--out", out / "test-dpo"],
                check=True,
            )
        if not completed(out, "test-report"):
            subprocess.run(
                [*command, "aggregate", "--pairs", base / "pairs", "--sft-run", base / "sft",
                 "--dpo-run", out / "dpo", "--grpo-run", base / "grpo",
                 "--sft-eval", base / "test-sft", "--dpo-eval", out / "test-dpo",
                 "--grpo-eval", base / "test-grpo", "--out", out / "test-report"],
                check=True,
            )


def run_seed(seed, lrs, gpus, allow_test, report_only):
    base = base_dir(seed)
    root = Path(f"outputs/dpo_lr_sweep_seed{seed}")
    cfg_path = main_config_path(seed)
    main_cfg = read_json(cfg_path)
    dpo_run_cfg = read_json(base / "dpo/run.json")["config"]
    if main_cfg["seed"] != seed or dpo_run_cfg["seed"] != seed:
        raise ValueError(f"Expected seed {seed} in {cfg_path} and {base}/dpo")
    if {k: v for k, v in dpo_run_cfg.items() if k != "grpo"} != {k: v for k, v in main_cfg.items() if k != "grpo"}:
        raise ValueError(f"{base}/dpo config differs from {cfg_path} outside grpo settings")
    pairs = read_json(base / "pairs/metrics.json")
    if pairs.get("sampling_rounds", 1) != 1 or pairs["generated_answers"] != 4 * main_cfg["alignment_size"]:
        raise ValueError(f"Expected one round of four answers per alignment question in {base}/pairs")

    if not report_only:
        root.mkdir(exist_ok=True)
        for label in lrs:
            run_lr(root, base, main_cfg, seed, label, gpus, allow_test)
            summarize_split(root, base, "validation")
            if allow_test:
                summarize_split(root, base, "test")
    elif not root.exists():
        print(f"Skipping missing {root} in --report-only mode")
        return

    val_table = summarize_split(root, base, "validation")
    if val_table:
        print(f"=== Validation DPO LR sweep comparison (seed {seed}) ===")
        print(val_table.read_text(encoding="utf-8"))
    test_table = summarize_split(root, base, "test")
    if test_table:
        print(f"=== Test DPO LR sweep comparison (seed {seed}) ===")
        print(test_table.read_text(encoding="utf-8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44), default=[42])
    cli.add_argument("--lrs", nargs="+", choices=list(LR_SPECS), default=list(LR_SPECS))
    cli.add_argument("--gpus", type=gpu_list, default="0,1,2,3")
    cli.add_argument("--allow-test", action="store_true", help="Also evaluate frozen official test split")
    cli.add_argument("--report-only", action="store_true", help="Rebuild tables from completed runs")
    args = cli.parse_args()
    if not args.report_only and len(args.gpus.split(",")) not in (1, 2, 4):
        cli.error("Use 1, 2 or 4 GPUs so DPO global_batch_size remains 16")

    for seed in args.seeds:
        run_seed(seed, args.lrs, args.gpus, args.allow_test, args.report_only)


if __name__ == "__main__":
    main()
