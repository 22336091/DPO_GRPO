"""Run decoupled GRPO (rollout batch 128, training batch 16) from a recorded main experiment."""
import argparse
import csv
import math
import subprocess
import sys
from itertools import groupby
from pathlib import Path

from src.common import dump_json, read_json, read_rows
from src.parallel import gpu_list


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def log_dir(run):
    return Path("logs") / run.relative_to("outputs")


def completed(run, stage):
    return (log_dir(run) / stage / "summary.json").exists()


def collect_updates(run):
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
        updates.append(dict(
            step=index + 1,
            rollout_step=next(iter(rollout_steps)),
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


def summarize_split(out, base, seed, split):
    ablation_d = Path("outputs") / f"grpo_ablation_seed{seed}/D"
    candidates = [
        ("GRPO-A (128/128)", base),
        ("GRPO-D (16/16)", ablation_d),
        ("GRPO-Decoupled (128/16)", out),
    ]
    summary = []
    for label, run in candidates:
        report = run / f"{split}-report/results.csv"
        if not report.exists():
            continue
        with report.open(encoding="utf-8") as stream:
            result = next(row for row in csv.DictReader(stream) if row["method"] == "grpo")
        metrics, groups, updates = collect_updates(run)
        if run == out:
            write_csv(out / "updates.csv", updates)
        batch = metrics["global_batch_size"]
        gen_batch = metrics.get("generation_batch_size", batch)
        steps = metrics["optimizer_steps"]
        rollouts = metrics.get("rollout_count", math.ceil(metrics["generated_answers"] / gen_batch))
        mixed = sum(row["mixed"] for row in updates)
        summary.append(dict(
            variant=label,
            generation_batch_size=gen_batch,
            global_batch_size=batch,
            rollout_count=rollouts,
            **result,
            rollout_wall_seconds=metrics.get("rollout_scoring_reference_wall_seconds"),
            mixed_group_rate=mixed / len(groups),
            mixed_groups_per_update=mixed / steps,
            zero_advantage_updates=sum(row["zero_advantage"] for row in updates),
            max_clip_ratio=max(row["clip_ratio"] for row in updates),
        ))
    if summary:
        target = out / f"comparison_{split}.csv"
        write_csv(target, summary)
        return target
    return None


def run_seed(seed, gpus, gen_batch, train_batch, allow_test, report_only):
    base = Path("outputs") / ("main" if seed == 42 else f"main_seed{seed}")
    out = Path("outputs") / f"grpo_decoupled_seed{seed}"
    config = read_json(base / "grpo/run.json")["config"]
    if config["seed"] != seed or config["num_generations"] != 4:
        raise ValueError(f"Expected matching seed {seed} and four completions per question in {base}")

    workers = len(gpus.split(","))
    group_unit = workers * config["num_generations"]
    if gen_batch % group_unit or train_batch % group_unit:
        raise ValueError(f"Batch sizes must be divisible by workers * num_generations ({group_unit})")
    if gen_batch < train_batch or gen_batch % train_batch:
        raise ValueError("generation_batch_size must be a positive multiple of train_batch_size")

    questions = gen_batch // group_unit
    cfg = {
        **config,
        "grpo_generation_questions_per_batch": questions,
        "grpo": {**config["grpo"], "target_global_batch_size": train_batch},
    }
    cfg_path = out / "config.json"

    if not report_only:
        out.mkdir(exist_ok=True)
        if cfg_path.exists():
            if read_json(cfg_path) != cfg:
                raise ValueError(f"Existing config in {cfg_path} differs from requested settings")
        else:
            dump_json(cfg_path, cfg)

        command = [sys.executable, "-m", "src", "--config", cfg_path]
        shared = ["--gpus", gpus, "--sft", base / "sft/model"]
        print(
            f"GRPO-Decoupled seed={seed}: generation_batch={gen_batch} ({questions} Q/GPU), "
            f"train_batch={train_batch}, updates/rollout={gen_batch // train_batch}",
            flush=True,
        )

        if not completed(out, "grpo"):
            subprocess.run(
                [*command, "grpo", *shared, "--epochs", "1", "--validate-thirds", "--out", out / "grpo"],
                check=True,
            )
        else:
            print(f"Seed {seed}: grpo training already completed, skipping")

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

    val_table = summarize_split(out, base, seed, "validation")
    if val_table:
        print(f"=== Validation comparison (seed {seed}) ===")
        print(val_table.read_text(encoding="utf-8"))
    if (out / "test-report/results.csv").exists():
        test_table = summarize_split(out, base, seed, "test")
        if test_table:
            print(f"=== Test comparison (seed {seed}) ===")
            print(test_table.read_text(encoding="utf-8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44), default=[42])
    cli.add_argument("--gpus", type=gpu_list, default="0,1,2,3")
    cli.add_argument("--generation-batch-size", type=int, default=128)
    cli.add_argument("--train-batch-size", type=int, default=16)
    cli.add_argument("--allow-test", action="store_true", help="Also evaluate frozen official test split")
    cli.add_argument("--report-only", action="store_true", help="Rebuild tables from completed runs")
    args = cli.parse_args()
    if len(args.gpus.split(",")) not in (1, 2, 4):
        cli.error("Use 1, 2 or 4 GPUs so batches contain whole question groups")
    for seed in args.seeds:
        run_seed(seed, args.gpus, args.generation_batch_size, args.train_batch_size,
                 args.allow_test, args.report_only)


if __name__ == "__main__":
    main()
