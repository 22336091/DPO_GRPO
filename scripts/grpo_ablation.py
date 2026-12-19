"""Run the GRPO batch-size ablation from a recorded main experiment."""
import argparse
import csv
import math
import subprocess
import sys
from itertools import groupby
from pathlib import Path

from src.common import dump_json, read_json, read_rows
from src.parallel import gpu_list

BATCH = {"A": 128, "B": 64, "C": 32, "D": 16}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def completed(run):
    logs = Path("logs") / run.relative_to("outputs")
    return (logs / "validation-report/summary.json").exists()


def summarize(root, base):
    summary = []
    for variant, batch in BATCH.items():
        run = base if variant == "A" else root / variant
        report = run / "validation-report/results.csv"
        if variant != "A" and not completed(run):
            continue
        with report.open(encoding="utf-8") as stream:
            result = next(row for row in csv.DictReader(stream) if row["method"] == "grpo")
        metrics = read_json(run / "grpo/metrics.json")
        steps = math.ceil(metrics["generated_answers"] / batch)
        if metrics["global_batch_size"] != batch or metrics["optimizer_steps"] != steps:
            raise ValueError(f"Unexpected update schedule in {run}")
        logs = Path("logs") / run.relative_to("outputs") / "grpo/train.jsonl"
        training = {row["step"]: row for row in read_rows(logs) if "loss" in row}
        groups = read_rows(run / "grpo/groups.jsonl")
        updates = []
        # Rollouts carry the number of completed updates, Trainer logs are one-based.
        for index, records in groupby(groups, key=lambda row: row["step"]):
            counts = [row["correct_count"] for row in records]
            expected = min(batch, metrics["generated_answers"] - index * batch)
            if index != len(updates) or 4 * len(counts) != expected:
                raise ValueError(f"Unexpected rollout at update {index + 1} in {run}")
            mixed = sum(0 < n < 4 for n in counts)
            log = training[index + 1]
            updates.append(dict(step=index + 1, questions=len(counts), all_wrong=counts.count(0),
                                all_correct=counts.count(4), mixed=mixed, zero_advantage=int(mixed == 0),
                                mean_reward=sum(counts) / (4 * len(counts)), kl=log["kl"],
                                grad_norm=log["grad_norm"], learning_rate=log["learning_rate"]))
        if len(updates) != steps:
            raise ValueError(f"Incomplete rollout history in {run}")
        write_csv(root / f"{variant}_updates.csv", updates)
        mixed = sum(row["mixed"] for row in updates)
        summary.append(dict(variant=variant, global_batch_size=batch, **result,
                            mixed_group_rate=mixed / len(groups), mixed_groups_per_update=mixed / steps,
                            zero_advantage_updates=sum(row["zero_advantage"] for row in updates)))
    write_csv(root / "comparison.csv", summary)


def run_variant(base, root, config, variant, gpus):
    batch = BATCH[variant]
    workers = len(gpus.split(","))
    questions = batch // (workers * config["num_generations"])
    cfg = {**config, "grpo_generation_questions_per_batch": questions,
           "grpo": {**config["grpo"], "target_global_batch_size": batch}}
    out = root / variant
    out.mkdir()
    dump_json(out / "config.json", cfg)
    print(f"GRPO-{variant}: batch={batch}, questions per GPU={questions}", flush=True)
    command = [sys.executable, "-m", "src", "--config", out / "config.json"]
    shared = ["--gpus", gpus, "--sft", base / "sft/model"]
    subprocess.run([*command, "grpo", *shared, "--epochs", "1", "--validate-thirds",
                    "--out", out / "grpo"], check=True)
    subprocess.run([*command, "evaluate", *shared, "--method", "grpo", "--split", "validation",
                    "--adapter", out / "grpo/adapter", "--out", out / "validation-grpo"], check=True)
    subprocess.run([*command, "aggregate", "--pairs", base / "pairs", "--sft-run", base / "sft",
                    "--dpo-run", base / "dpo", "--grpo-run", out / "grpo",
                    "--sft-eval", base / "validation-sft", "--dpo-eval", base / "validation-dpo",
                    "--grpo-eval", out / "validation-grpo", "--out", out / "validation-report"], check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    cli.add_argument("--gpus", type=gpu_list, default="0,1,2,3")
    cli.add_argument("--variants", nargs="+", choices=list("BCD"), default=list("BCD"))
    cli.add_argument("--report-only", action="store_true", help="Rebuild tables from completed runs")
    args = cli.parse_args()
    if len(args.gpus.split(",")) not in (1, 2, 4):
        cli.error("Use 1, 2 or 4 GPUs so batches contain whole question groups")
    base = Path("outputs") / ("main" if args.seed == 42 else f"main_seed{args.seed}")
    root = Path("outputs") / f"grpo_ablation_seed{args.seed}"
    config = read_json(base / "grpo/run.json")["config"]
    if config["seed"] != args.seed or config["num_generations"] != 4:
        cli.error("Expected matching main seed and four completions per question")
    root.mkdir(exist_ok=True)
    summarize(root, base)
    if not args.report_only:
        for variant in args.variants:
            if completed(root / variant):
                print(f"GRPO-{variant} already completed, skipping")
                continue
            run_variant(base, root, config, variant, args.gpus)
            summarize(root, base)
    print((root / "comparison.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
