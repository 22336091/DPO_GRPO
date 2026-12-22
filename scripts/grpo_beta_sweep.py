"""Run a decoupled GRPO (128/16, lr=1e-4) beta sweep (beta = 0.0, 0.02, 0.04 [reused], 0.06, 0.08, 0.1, 0.2)."""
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

# label -> (grpo.beta, config tag)
# beta=0.04 is reused directly from outputs/grpo_lr_sweep_seed{seed}/1e-4.
BETA_SPECS = {
    "0.0": (0.0, "0"),
    "0.02": (0.02, "0p02"),
    "0.06": (0.06, "0p06"),
    "0.08": (0.08, "0p08"),
    "0.1": (0.1, "0p1"),
    "0.2": (0.2, "0p2"),
}
ORDERED_LABELS = ("0.0", "0.02", "0.04", "0.06", "0.08", "0.1", "0.2")
BASELINE_LR = 1e-4
BASELINE_BETA = 0.04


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


def beta004_dir(seed):
    return Path(f"outputs/grpo_lr_sweep_seed{seed}/1e-4")


def lr1e4_config_path(seed):
    return Path("configs/grpo_lr1e4.json") if seed == 42 else Path(f"configs/grpo_lr1e4_seed{seed}.json")


def beta_config_path(label, seed):
    tag = BETA_SPECS[label][1]
    suffix = "" if seed == 42 else f"_seed{seed}"
    return Path(f"configs/grpo_lr1e4_beta{tag}{suffix}.json")


def verify_config(cfg, ref_cfg, seed, label):
    expected_beta = BETA_SPECS[label][0]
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
    if not math.isclose(cfg["grpo"]["learning_rate"], BASELINE_LR, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Expected grpo.learning_rate == {BASELINE_LR}, got {cfg['grpo']['learning_rate']}")
    if not math.isclose(cfg["grpo"]["beta"], expected_beta, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Expected grpo.beta == {expected_beta}, got {cfg['grpo']['beta']}")
    expected = {**ref_cfg, "grpo": {**ref_cfg["grpo"], "beta": cfg["grpo"]["beta"]}}
    if cfg != expected:
        raise ValueError(f"Config for beta={label} (seed {seed}) differs from {lr1e4_config_path(seed)} outside grpo.beta")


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
            kl=log.get("kl"),
            clip_ratio=log.get("clip_ratio/region_mean", 0.0),
            grad_norm=log["grad_norm"],
            learning_rate=log["learning_rate"],
        ))
    if len(updates) != steps:
        raise ValueError(f"Incomplete update history in {run}: {len(updates)} != {steps}")
    return metrics, groups, updates


def summarize_split(root, reused, split):
    candidates = [
        (label, reused if label == "0.04" else root / label)
        for label in ORDERED_LABELS
    ]
    summary = []
    for label, run in candidates:
        report = run / f"{split}-report/results.csv"
        if not report.exists():
            continue
        with report.open(encoding="utf-8") as stream:
            result = next(row for row in csv.DictReader(stream) if row["method"] == "grpo")
        metrics, groups, updates = collect_grpo_updates(run)
        if root.exists():
            write_csv(root / f"{label}_updates.csv", updates)
        run_cfg = read_json(run / "grpo/run.json")["config"]
        beta = run_cfg["grpo"]["beta"]
        batch = metrics["global_batch_size"]
        gen_batch = metrics.get("generation_batch_size", batch)
        steps = metrics["optimizer_steps"]
        rollouts = metrics.get("rollout_count", math.ceil(metrics["generated_answers"] / gen_batch))
        all_wrong = sum(row["all_wrong"] for row in updates)
        all_correct = sum(row["all_correct"] for row in updates)
        mixed = sum(row["mixed"] for row in updates)
        total_groups = len(groups)
        kls = [row["kl"] for row in updates if row["kl"] is not None]
        mean_kl = statistics.mean(kls) if kls else None
        final_kl = kls[-1] if kls else None
        max_kl = max(kls) if kls else None
        mean_kl_penalty = beta * mean_kl if mean_kl is not None else 0.0
        clips = [row["clip_ratio"] for row in updates]
        off_clips = [row["clip_ratio"] for row in updates if row["is_off_policy"]]
        grad_norms = [row["grad_norm"] for row in updates]
        summary.append(dict(
            beta_label=label,
            beta=beta,
            learning_rate=run_cfg["grpo"]["learning_rate"],
            generation_batch_size=gen_batch,
            global_batch_size=batch,
            rollout_count=rollouts,
            **result,
            rollout_wall_seconds=metrics.get("rollout_scoring_reference_wall_seconds"),
            all_wrong_group_rate=all_wrong / total_groups,
            all_correct_group_rate=all_correct / total_groups,
            zero_variance_group_rate=(all_wrong + all_correct) / total_groups,
            mixed_group_rate=mixed / total_groups,
            mixed_groups_per_update=mixed / steps,
            online_mean_reward=sum(row["correct_count"] for row in groups) / (total_groups * 4),
            zero_advantage_updates=sum(row["zero_advantage"] for row in updates),
            mean_kl=mean_kl,
            final_kl=final_kl,
            max_kl=max_kl,
            mean_kl_penalty=mean_kl_penalty,
            mean_clip_ratio=statistics.mean(clips),
            off_policy_mean_clip_ratio=statistics.mean(off_clips) if off_clips else 0.0,
            max_clip_ratio=max(clips),
            mean_grad_norm=statistics.mean(grad_norms),
            max_grad_norm=max(grad_norms),
            clipped_grad_steps=sum(norm >= 1.0 for norm in grad_norms),
        ))
    if summary and root.exists():
        target = root / f"comparison_{split}.csv"
        write_csv(target, summary)
        return target
    return None


def run_beta(root, base, ref_cfg, seed, label, gpus, allow_test):
    cfg_path = beta_config_path(label, seed)
    cfg = read_json(cfg_path)
    verify_config(cfg, ref_cfg, seed, label)

    out = root / label
    out.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "src", "--config", cfg_path]
    shared = ["--gpus", gpus, "--sft", base / "sft/model"]
    print(
        f"GRPO beta sweep seed={seed} (decoupled 128/16, lr=1e-4): beta={label}, config={cfg_path}",
        flush=True,
    )

    if not completed(out, "grpo"):
        subprocess.run(
            [*command, "grpo", *shared, "--epochs", "1", "--validate-thirds", "--out", out / "grpo"],
            check=True,
        )
    else:
        print(f"Seed {seed} beta={label}: grpo training already completed, skipping")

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


def run_seed(seed, betas, gpus, allow_test, report_only):
    base = base_dir(seed)
    reused = beta004_dir(seed)
    root = Path(f"outputs/grpo_beta_sweep_seed{seed}")
    ref_cfg_path = lr1e4_config_path(seed)
    ref_cfg = read_json(ref_cfg_path)
    if ref_cfg["seed"] != seed:
        raise ValueError(f"Expected seed {seed} in {ref_cfg_path}, got {ref_cfg['seed']}")
    if not math.isclose(ref_cfg["grpo"]["learning_rate"], BASELINE_LR, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Expected lr={BASELINE_LR} in {ref_cfg_path}")
    if not math.isclose(ref_cfg["grpo"]["beta"], BASELINE_BETA, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Expected beta={BASELINE_BETA} in {ref_cfg_path}")

    reused_cfg = read_json(reused / "grpo/run.json")["config"]
    if reused_cfg != ref_cfg:
        raise ValueError(f"Expected {reused}/grpo config to match {ref_cfg_path} (seed {seed}, lr=1e-4, beta=0.04)")
    reused_metrics = read_json(reused / "grpo/metrics.json")
    if reused_metrics.get("generation_batch_size") != 128 or reused_metrics.get("global_batch_size") != 16:
        raise ValueError(f"Expected decoupled 128/16 baseline in {reused}/grpo/metrics.json")
    collect_grpo_updates(reused)

    for label in betas:
        verify_config(read_json(beta_config_path(label, seed)), ref_cfg, seed, label)

    if not report_only:
        root.mkdir(parents=True, exist_ok=True)
        for label in betas:
            run_beta(root, base, ref_cfg, seed, label, gpus, allow_test)
            summarize_split(root, reused, "validation")
            if allow_test:
                summarize_split(root, reused, "test")
    elif not root.exists():
        print(f"Skipping missing {root} in --report-only mode (configs and beta=0.04 baseline verified)")
        return

    val_table = summarize_split(root, reused, "validation")
    if val_table:
        print(f"=== Validation GRPO beta sweep (seed {seed}, decoupled 128/16, lr=1e-4) ===")
        print(val_table.read_text(encoding="utf-8"))
    test_table = summarize_split(root, reused, "test")
    if test_table:
        print(f"=== Test GRPO beta sweep (seed {seed}, decoupled 128/16, lr=1e-4) ===")
        print(test_table.read_text(encoding="utf-8"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, choices=(42, 43, 44), default=[42, 43, 44])
    cli.add_argument("--betas", nargs="+", choices=list(BETA_SPECS), default=list(BETA_SPECS))
    cli.add_argument("--gpus", type=gpu_list, default="0,1,2,3")
    cli.add_argument("--allow-test", action="store_true", help="Also evaluate frozen official test split")
    cli.add_argument("--report-only", action="store_true", help="Verify configs and rebuild tables from completed runs")
    args = cli.parse_args()
    if not args.report_only and len(args.gpus.split(",")) != 4:
        cli.error("Use 4 GPUs so decoupled GRPO matches main (generation_batch=128, train_batch=16)")

    for seed in args.seeds:
        run_seed(seed, args.betas, args.gpus, args.allow_test, args.report_only)


if __name__ == "__main__":
    main()
