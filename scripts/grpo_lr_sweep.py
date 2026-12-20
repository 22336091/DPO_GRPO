"""Run a decoupled GRPO (128/16) learning-rate sweep (1e-5, 2e-5, 5e-5, 1e-4)."""
import argparse
import csv
import math
import statistics
import subprocess
import sys
from itertools import groupby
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
    return Path(f"configs/grpo_lr{tag}{suffix}.json")


def verify_config(cfg, main_cfg, seed, expected_lr):
    if cfg["seed"] != seed:
        raise ValueError(f"Expected seed {seed} in config, got {cfg['seed']}")
    if cfg["num_generations"] != 4:
        raise ValueError(f"Expected num_generations == 4, got {cfg['num_generations']}")
    if cfg["grpo_generation_questions_per_batch"] != 8:
        raise ValueError(
            f"Expected grpo_generation_questions_per_batch == 8, got {cfg['grpo_generation_questions_per_batch']}"
        )
    if cfg["grpo"]["target_global_batch_size"] != 16:
        raise ValueError(
            f"Expected decoupled grpo.target_global_batch_size == 16, got {cfg['grpo']['target_global_batch_size']}"
        )
    if not math.isclose(cfg["grpo"]["learning_rate"], expected_lr, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Expected grpo.learning_rate == {expected_lr}, got {cfg['grpo']['learning_rate']}")
    baseline = {**main_cfg, "grpo": {**main_cfg["grpo"], "learning_rate": cfg["grpo"]["learning_rate"]}}
    if cfg != baseline:
        raise ValueError(f"Sweep config differs from {main_config_path(seed)} outside grpo.learning_rate")


def collect_grpo_updates(run):
    metrics = read_json(run / "grpo/metrics.json")
    batch = metrics["global_batch_size"]
    gen_batch = metrics.get("generation_batch_size", batch)
    steps = math.ceil(metrics["generated_answers"] / batch)
    rollouts = math.ceil(metrics["generated_answers"] / gen_batch)
    if metrics["optimizer_steps"] != steps:
        raise ValueError(f"Unexpected optimizer steps in {run}: {metrics['optimizer_steps']} != {steps}")
    if "rollout_count" in metrics and metrics["rollout_count"] != rollouts:
        raise ValueError(f"Unexpected rollout count in {run}: {metrics['rollout_count']} != {rollouts}")

    training = {row["step"]: row for row in read_rows(log_dir(run) / "grpo/train.jsonl") if "loss" in row}
    groups = read_rows(run / "grpo/groups.jsonl")
    updates = []
    # Groups store zero-based optimizer update step; Trainer logs are one-based.
    for index, records in groupby(groups, key=lambda row: row["step"]):
        chunk = list(records)
        counts = [row["correct_count"] for row in chunk]
        expected = min(batch, metrics["generated_answers"] - index * batch)
        if index != len(updates) or 4 * len(counts) != expected:
            raise ValueError(f"Unexpected update grouping at step {index + 1} in {run}")
        mixed = sum(0 < n < 4 for n in counts)
        log = training[index + 1]
        rollout_steps = {row.get("rollout_step", index) for row in chunk}
        if len(rollout_steps) != 1:
            raise ValueError(f"Mixed rollout policies inside update {index + 1} in {run}")
        rollout_step = next(iter(rollout_steps))
        updates.append(dict(
            step=index + 1,
            rollout_step=rollout_step,
            is_off_policy=int(index > rollout_step),
            questions=len(counts),
            all_wrong=counts.count(0),
            all_correct=counts.count(4),
            mixed=mixed,
            zero_advantage=int(mixed == 0),
            mean_reward=sum(counts) / (4 * len(counts)),
            kl=log["kl"],
            clip_ratio=log.get("clip_ratio/region_mean", 0.0),
            grad_norm=log["grad_norm"],
            learning_rate=log["learning_rate"],
        ))
    if len(updates) != steps:
        raise ValueError(f"Incomplete update history in {run}: {len(updates)} != {steps}")
    return metrics, groups, updates


def summarize_split(root, base, split):
    candidates = [("5e-6", base)] + [(label, root / label) for label in LR_SPECS]
    summary = []
    for label, run in candidates:
        report = run / f"{split}-report/results.csv"
        if not report.exists():
            continue
        with report.open(encoding="utf-8") as stream:
            result = next(row for row in csv.DictReader(stream) if row["method"] == "grpo")
        metrics, groups, updates = collect_grpo_updates(run)
        write_csv(root / f"{label}_updates.csv", updates)
        run_cfg = read_json(run / "grpo/run.json")["config"]
        batch = metrics["global_batch_size"]
        gen_batch = metrics.get("generation_batch_size", batch)
        steps = metrics["optimizer_steps"]
        rollouts = metrics.get("rollout_count", math.ceil(metrics["generated_answers"] / gen_batch))
        mixed = sum(row["mixed"] for row in updates)
        kls = [row["kl"] for row in updates]
        clips = [row["clip_ratio"] for row in updates]
        off_clips = [row["clip_ratio"] for row in updates if row["is_off_policy"]]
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
            mixed_groups_per_update=mixed / steps,
            zero_advantage_updates=sum(row["zero_advantage"] for row in updates),
            final_kl=kls[-1],
            max_kl=max(kls),
            mean_clip_ratio=statistics.mean(clips),
            off_policy_mean_clip_ratio=statistics.mean(off_clips) if off_clips else 0.0,
            max_clip_ratio=max(clips),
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
    print(
        f"GRPO LR sweep seed={seed} (decoupled 128/16): lr={label}, config={cfg_path}",
        flush=True,
    )

    if not completed(out, "grpo"):
        subprocess.run(
            [*command, "grpo", *shared, "--epochs", "1", "--validate-thirds", "--out", out / "grpo"],
            check=True,
        )
    else:
        print(f"Seed {seed} LR {label}: grpo training already completed, skipping")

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


def run_seed(seed, lrs, gpus, allow_test, report_only):
    base = base_dir(seed)
    root = Path(f"outputs/grpo_lr_sweep_seed{seed}")
    cfg_path = main_config_path(seed)
    main_cfg = read_json(cfg_path)
    grpo_run_cfg = read_json(base / "grpo/run.json")["config"]
    if main_cfg["seed"] != seed or grpo_run_cfg != main_cfg:
        raise ValueError(f"Expected {base}/grpo config to match {cfg_path} (seed {seed}, decoupled 128/16)")
    grpo_metrics = read_json(base / "grpo/metrics.json")
    if grpo_metrics.get("generation_batch_size") != 128 or grpo_metrics.get("global_batch_size") != 16:
        raise ValueError(f"Expected decoupled 128/16 baseline in {base}/grpo/metrics.json")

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
        print(f"=== Validation GRPO LR sweep comparison (seed {seed}, decoupled 128/16) ===")
        print(val_table.read_text(encoding="utf-8"))
    test_table = summarize_split(root, base, "test")
    if test_table:
        print(f"=== Test GRPO LR sweep comparison (seed {seed}, decoupled 128/16) ===")
        print(test_table.read_text(encoding="utf-8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44), default=[42])
    cli.add_argument("--lrs", nargs="+", choices=list(LR_SPECS), default=list(LR_SPECS))
    cli.add_argument("--gpus", type=gpu_list, default="0,1,2,3")
    cli.add_argument("--allow-test", action="store_true", help="Also evaluate frozen official test split")
    cli.add_argument("--report-only", action="store_true", help="Rebuild tables from completed runs")
    args = cli.parse_args()
    if not args.report_only and len(args.gpus.split(",")) != 4:
        cli.error("Use 4 GPUs so decoupled GRPO matches main (generation_batch=128, train_batch=16)")

    for seed in args.seeds:
        run_seed(seed, args.lrs, args.gpus, args.allow_test, args.report_only)


if __name__ == "__main__":
    main()
