"""Rebuild all final 3-seed summary tables directly from raw outputs and logs (no GPU required).

This script re-scores every saved prediction in ``outputs/`` with the frozen project verifier
(``src.common.score``), cross-checks against stored prediction labels and ``results.csv``
reports, and aggregates 3-seed ``mean±std`` tables for all 6 formal experiment groups.
"""
import argparse
import csv
import json
import math
import statistics
from itertools import groupby
from pathlib import Path

from src.common import VERIFIER_VERSION, dump_json, read_json, read_rows, score

SEEDS = (42, 43, 44)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def log_dir(run):
    return Path("logs") / run.relative_to("outputs")


def main_dir(seed):
    return Path("outputs/main") if seed == 42 else Path(f"outputs/main_seed{seed}")


def budget_dpo_dir(seed):
    return Path("outputs/budget_dpo") if seed == 42 else Path(f"outputs/budget_dpo_seed{seed}")


def group_reward_std(count, size):
    if count in (0, size):
        return 0.0
    return math.sqrt(count * (size - count) / (size * (size - 1)))


class AuditContext:
    def __init__(self):
        self.eval_cache = {}
        self.train_cache = {}
        self.total_predictions_verified = 0
        self.verifier_mismatches = 0
        self.csv_crosschecks = 0
        self.csv_mismatches = 0

    def evaluate_dir(self, eval_path, expected_count=4):
        key = str(eval_path)
        if key in self.eval_cache:
            return self.eval_cache[key]

        pred_path = eval_path / "predictions.jsonl"
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing raw predictions: {pred_path}")

        by_question = {}
        with pred_path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                recomputed = score(row["completion"], row["gold"])
                self.total_predictions_verified += 1
                if (
                    row.get("reward") != recomputed["reward"]
                    or row.get("format_valid") != recomputed["format_valid"]
                    or row.get("error") != recomputed["error"]
                ):
                    self.verifier_mismatches += 1
                    raise ValueError(
                        f"Verifier mismatch in {pred_path} for {row['id']} ({row['mode']}:{row['sample_index']})"
                    )

                q = by_question.setdefault(row["id"], {"greedy": {}, "sample": {}})
                mode = row["mode"]
                idx = row["sample_index"]
                q[mode][idx] = {
                    "reward": recomputed["reward"],
                    "format_valid": int(recomputed["format_valid"]),
                    "error": recomputed["error"],
                    "generated_tokens": row["generated_tokens"],
                    "truncated": int(row["truncated"]),
                }

        ids = sorted(by_question)
        n_q = len(ids)
        if n_q == 0:
            raise ValueError(f"No predictions found in {pred_path}")

        greedy_rows = []
        sample_pass1 = []
        sample_passk = []
        all_tokens = []
        all_trunc = []

        for qid in ids:
            entry = by_question[qid]
            if set(entry["greedy"]) != {0} or set(entry["sample"]) != set(range(expected_count)):
                raise ValueError(f"Incomplete greedy/sample set in {pred_path} for {qid}")
            g = entry["greedy"][0]
            s_rows = [entry["sample"][i] for i in range(expected_count)]
            greedy_rows.append(g)
            s_hits = sum(r["reward"] for r in s_rows)
            sample_pass1.append(s_hits / expected_count)
            sample_passk.append(int(s_hits > 0))
            for r in [g] + s_rows:
                all_tokens.append(r["generated_tokens"])
                all_trunc.append(r["truncated"])

        valid_cnt = sum(r["format_valid"] for r in greedy_rows)
        greedy_correct = sum(r["reward"] for r in greedy_rows)
        result = {
            "questions": n_q,
            "greedy_pass_rate": greedy_correct / n_q,
            "greedy_format_rate": valid_cnt / n_q,
            "accuracy_when_valid": (greedy_correct / valid_cnt) if valid_cnt else None,
            "sample_pass_at_1": sum(sample_pass1) / n_q,
            "pass_at_4": sum(sample_passk) / n_q,
            "mean_completion_tokens": sum(all_tokens) / len(all_tokens),
            "truncation_rate": sum(all_trunc) / len(all_trunc),
            "greedy_truncated_rate": sum(r["truncated"] for r in greedy_rows) / n_q,
        }
        self.eval_cache[key] = result
        return result

    def crosscheck_results_csv(self, report_dir, method, eval_metrics, train_metrics):
        csv_path = report_dir / "results.csv"
        if not csv_path.exists():
            return
        with csv_path.open(encoding="utf-8") as stream:
            row = next((r for r in csv.DictReader(stream) if r["method"] == method), None)
        if row is None:
            raise ValueError(f"Method {method} missing from {csv_path}")

        checks = [
            ("greedy_pass_rate", eval_metrics["greedy_pass_rate"]),
            ("greedy_format_rate", eval_metrics["greedy_format_rate"]),
            ("sample_pass_at_1", eval_metrics["sample_pass_at_1"]),
            ("pass_at_4", eval_metrics["pass_at_4"]),
            ("mean_completion_tokens", eval_metrics["mean_completion_tokens"]),
            ("truncation_rate", eval_metrics["truncation_rate"]),
            ("train_gpu_hours", train_metrics["train_gpu_hours"]),
        ]
        for col, computed in checks:
            stored = float(row[col])
            self.csv_crosschecks += 1
            if not math.isclose(stored, computed, rel_tol=1e-9, abs_tol=1e-9):
                self.csv_mismatches += 1
                raise ValueError(
                    f"Crosscheck mismatch for {col} in {csv_path} ({method}): stored={stored} vs computed={computed}"
                )

    def read_train_metrics(self, method, train_dirs):
        key = (method, tuple(str(p) for p in train_dirs))
        if key in self.train_cache:
            return self.train_cache[key]

        if method == "base" or not train_dirs:
            out = {
                "train_gpu_hours": 0.0,
                "train_wall_seconds": 0.0,
                "peak_allocated_gib": 0.0,
                "peak_reserved_gib": 0.0,
                "optimizer_steps": 0,
                "alignment_generated_answers": 0,
                "policy_training_tokens": 0,
                "learning_rate": None,
                "beta": None,
                "group_size": None,
                "pair_count": None,
                "zero_variance_group_rate": None,
                "mixed_group_rate": None,
                "zero_advantage_updates": None,
                "mean_group_reward_std": None,
                "online_mean_reward": None,
                "mean_kl": None,
                "final_kl": None,
                "max_kl": None,
                "mean_clip_ratio": None,
                "mean_grad_norm": None,
                "final_rewards_chosen": None,
                "final_rewards_rejected": None,
                "final_rewards_margins": None,
            }
            self.train_cache[key] = out
            return out

        metas = [read_json(p / "metrics.json") for p in train_dirs]
        last_dir = train_dirs[-1]
        last_meta = metas[-1]
        last_cfg = read_json(last_dir / "run.json")["config"]

        gpu_hours = sum(sum(ph["gpu_hours"] for ph in m["phases"].values()) for m in metas)
        wall_secs = sum(sum(ph["wall_seconds"] for ph in m["phases"].values()) for m in metas)
        peak_alloc = max(max(ph["peak_allocated_gib"] for ph in m["phases"].values()) for m in metas)
        peak_res = max(max(ph["peak_reserved_gib"] for ph in m["phases"].values()) for m in metas)

        sampling_meta = metas[0] if method == "dpo" else last_meta
        out = {
            "train_gpu_hours": gpu_hours,
            "train_wall_seconds": wall_secs,
            "peak_allocated_gib": peak_alloc,
            "peak_reserved_gib": peak_res,
            "optimizer_steps": last_meta["optimizer_steps"],
            "alignment_generated_answers": sampling_meta.get("generated_answers", 0),
            "policy_training_tokens": last_meta["policy_training_tokens"],
            "learning_rate": last_cfg[method]["learning_rate"],
            "beta": last_cfg[method].get("beta"),
            "group_size": (
                last_meta.get("num_generations")
                or last_cfg["grpo"].get("num_generations", last_cfg["num_generations"])
                if method == "grpo"
                else None
            ),
            "pair_count": sampling_meta.get("pair_count") if method == "dpo" else None,
            "zero_variance_group_rate": None,
            "mixed_group_rate": sampling_meta.get("mixed_group_rate") if method == "dpo" else None,
            "zero_advantage_updates": None,
            "mean_group_reward_std": None,
            "online_mean_reward": None,
            "mean_kl": None,
            "final_kl": None,
            "max_kl": None,
            "mean_clip_ratio": None,
            "mean_grad_norm": None,
            "final_rewards_chosen": None,
            "final_rewards_rejected": None,
            "final_rewards_margins": None,
        }

        train_log_path = log_dir(last_dir) / "train.jsonl"
        if train_log_path.exists():
            step_logs = [row for row in read_rows(train_log_path) if "loss" in row]
            if step_logs:
                grad_norms = [row["grad_norm"] for row in step_logs if "grad_norm" in row]
                if grad_norms:
                    out["mean_grad_norm"] = statistics.mean(grad_norms)
                if method == "dpo":
                    last_step = step_logs[-1]
                    out["final_rewards_chosen"] = last_step.get("rewards/chosen")
                    out["final_rewards_rejected"] = last_step.get("rewards/rejected")
                    out["final_rewards_margins"] = last_step.get("rewards/margins")
                elif method == "grpo":
                    kls = [row["kl"] for row in step_logs if row.get("kl") is not None]
                    if kls:
                        out["mean_kl"] = statistics.mean(kls)
                        out["final_kl"] = kls[-1]
                        out["max_kl"] = max(kls)
                    clips = [row.get("clip_ratio/region_mean", 0.0) for row in step_logs]
                    out["mean_clip_ratio"] = statistics.mean(clips)

        if method == "grpo":
            groups_path = last_dir / "groups.jsonl"
            if groups_path.exists():
                size = out["group_size"]
                groups = read_rows(groups_path)
                total_groups = len(groups)
                all_wrong = sum(1 for g in groups if g["correct_count"] == 0)
                all_correct = sum(1 for g in groups if g["correct_count"] == size)
                mixed = total_groups - all_wrong - all_correct
                out["zero_variance_group_rate"] = (all_wrong + all_correct) / total_groups
                out["mixed_group_rate"] = mixed / total_groups
                out["mean_group_reward_std"] = statistics.mean(
                    group_reward_std(g["correct_count"], size) for g in groups
                )
                out["online_mean_reward"] = sum(g["correct_count"] for g in groups) / (total_groups * size)
                zero_steps = 0
                for _, chunk in groupby(groups, key=lambda r: r["step"]):
                    if all(r["correct_count"] in (0, size) for r in chunk):
                        zero_steps += 1
                out["zero_advantage_updates"] = zero_steps

        self.train_cache[key] = out
        return out


def read_bootstrap_vs_sft(report_dir, method):
    if method not in ("dpo", "grpo") or report_dir is None:
        return None, None, None, None
    pb_path = report_dir / "paired_bootstrap.json"
    if not pb_path.exists():
        return None, None, None, None
    pb = read_json(pb_path)
    entry = pb.get(f"{method}-sft", {}).get("greedy_pass_rate")
    if not entry:
        return None, None, None, None
    diff = entry["difference_pp"]
    lo, hi = entry["ci95_pp"]
    sig = 1 if lo > 0 else (-1 if hi < 0 else 0)
    return diff, lo, hi, sig


def build_experiment_specs():
    """Return ordered list of (exp_id, exp_title, configs) for all 6 formal experiments."""
    return [
        (
            "exp1_main",
            "一、主实验（Base / SFT / DPO / GRPO 基线对照）",
            [
                {
                    "label": "Base (0-shot)",
                    "method": "base",
                    "seeds": [None],
                    "paths": lambda s: (
                        [],
                        Path("outputs/base/validation-base-0shot"),
                        Path("outputs/base/test-base-0shot"),
                        None,
                        None,
                    ),
                },
                {
                    "label": "Base (4-shot)",
                    "method": "base",
                    "seeds": [None],
                    "paths": lambda s: (
                        [],
                        Path("outputs/base/validation-base-4shot"),
                        Path("outputs/base/test-base-4shot"),
                        None,
                        None,
                    ),
                },
                {
                    "label": "SFT (1e-4)",
                    "method": "sft",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [main_dir(s) / "sft"],
                        main_dir(s) / "validation-sft",
                        main_dir(s) / "test-sft",
                        main_dir(s) / "validation-report",
                        main_dir(s) / "test-report",
                    ),
                },
                {
                    "label": "DPO (5e-6, 1r1e)",
                    "method": "dpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [main_dir(s) / "pairs", main_dir(s) / "dpo"],
                        main_dir(s) / "validation-dpo",
                        main_dir(s) / "test-dpo",
                        main_dir(s) / "validation-report",
                        main_dir(s) / "test-report",
                    ),
                },
                {
                    "label": "GRPO (5e-6, 128/16)",
                    "method": "grpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [main_dir(s) / "grpo"],
                        main_dir(s) / "validation-grpo",
                        main_dir(s) / "test-grpo",
                        main_dir(s) / "validation-report",
                        main_dir(s) / "test-report",
                    ),
                },
            ],
        ),
        (
            "exp2_budget_dpo",
            "二、DPO 等预算实验（6 轮采样 + 训练 1 轮，DPO-C）",
            [
                {
                    "label": "SFT (baseline)",
                    "method": "sft",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [main_dir(s) / "sft"],
                        main_dir(s) / "validation-sft",
                        main_dir(s) / "test-sft",
                        main_dir(s) / "validation-report",
                        main_dir(s) / "test-report",
                    ),
                },
                {
                    "label": "DPO (1r1e, 5e-6)",
                    "method": "dpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [main_dir(s) / "pairs", main_dir(s) / "dpo"],
                        main_dir(s) / "validation-dpo",
                        main_dir(s) / "test-dpo",
                        main_dir(s) / "validation-report",
                        main_dir(s) / "test-report",
                    ),
                },
                {
                    "label": "DPO-C (6r1e, 5e-6)",
                    "method": "dpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [budget_dpo_dir(s) / "pairs", budget_dpo_dir(s) / "dpo"],
                        budget_dpo_dir(s) / "validation-dpo",
                        budget_dpo_dir(s) / "test-dpo",
                        budget_dpo_dir(s) / "validation-report",
                        budget_dpo_dir(s) / "test-report",
                    ),
                },
                {
                    "label": "GRPO (main, 5e-6)",
                    "method": "grpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [main_dir(s) / "grpo"],
                        main_dir(s) / "validation-grpo",
                        main_dir(s) / "test-grpo",
                        main_dir(s) / "validation-report",
                        main_dir(s) / "test-report",
                    ),
                },
            ],
        ),
        (
            "exp3_dpo_lr_sweep",
            "三、DPO 学习率消融实验（5e-6 ~ 1e-4）",
            [
                {
                    "label": "lr=5e-6 (main)",
                    "method": "dpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [main_dir(s) / "pairs", main_dir(s) / "dpo"],
                        main_dir(s) / "validation-dpo",
                        main_dir(s) / "test-dpo",
                        main_dir(s) / "validation-report",
                        main_dir(s) / "test-report",
                    ),
                },
            ]
            + [
                {
                    "label": f"lr={lr}",
                    "method": "dpo",
                    "seeds": list(SEEDS),
                    "paths": (lambda lr_val: lambda s: (
                        [main_dir(s) / "pairs", Path(f"outputs/dpo_lr_sweep_seed{s}/{lr_val}/dpo")],
                        Path(f"outputs/dpo_lr_sweep_seed{s}/{lr_val}/validation-dpo"),
                        Path(f"outputs/dpo_lr_sweep_seed{s}/{lr_val}/test-dpo"),
                        Path(f"outputs/dpo_lr_sweep_seed{s}/{lr_val}/validation-report"),
                        Path(f"outputs/dpo_lr_sweep_seed{s}/{lr_val}/test-report"),
                    ))(lr),
                }
                for lr in ("1e-5", "2e-5", "5e-5", "1e-4")
            ],
        ),
        (
            "exp4_grpo_lr_sweep",
            "四、GRPO 学习率消融实验（解耦 128/16，5e-6 ~ 1e-4）",
            [
                {
                    "label": "lr=5e-6 (main)",
                    "method": "grpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [main_dir(s) / "grpo"],
                        main_dir(s) / "validation-grpo",
                        main_dir(s) / "test-grpo",
                        main_dir(s) / "validation-report",
                        main_dir(s) / "test-report",
                    ),
                },
            ]
            + [
                {
                    "label": f"lr={lr}",
                    "method": "grpo",
                    "seeds": list(SEEDS),
                    "paths": (lambda lr_val: lambda s: (
                        [Path(f"outputs/grpo_lr_sweep_seed{s}/{lr_val}/grpo")],
                        Path(f"outputs/grpo_lr_sweep_seed{s}/{lr_val}/validation-grpo"),
                        Path(f"outputs/grpo_lr_sweep_seed{s}/{lr_val}/test-grpo"),
                        Path(f"outputs/grpo_lr_sweep_seed{s}/{lr_val}/validation-report"),
                        Path(f"outputs/grpo_lr_sweep_seed{s}/{lr_val}/test-report"),
                    ))(lr),
                }
                for lr in ("1e-5", "2e-5", "5e-5", "1e-4")
            ],
        ),
        (
            "exp5_grpo_group_sweep",
            "五、GRPO 同题采样数消融实验（G ∈ {2, 4, 8, 16}）",
            [
                {
                    "label": "G=2",
                    "method": "grpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [Path(f"outputs/grpo_group_sweep_seed{s}/g2/grpo")],
                        Path(f"outputs/grpo_group_sweep_seed{s}/g2/validation-grpo"),
                        Path(f"outputs/grpo_group_sweep_seed{s}/g2/test-grpo"),
                        Path(f"outputs/grpo_group_sweep_seed{s}/g2/validation-report"),
                        Path(f"outputs/grpo_group_sweep_seed{s}/g2/test-report"),
                    ),
                },
                {
                    "label": "G=4 (main)",
                    "method": "grpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [main_dir(s) / "grpo"],
                        main_dir(s) / "validation-grpo",
                        main_dir(s) / "test-grpo",
                        main_dir(s) / "validation-report",
                        main_dir(s) / "test-report",
                    ),
                },
                {
                    "label": "G=8",
                    "method": "grpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [Path(f"outputs/grpo_group_sweep_seed{s}/g8/grpo")],
                        Path(f"outputs/grpo_group_sweep_seed{s}/g8/validation-grpo"),
                        Path(f"outputs/grpo_group_sweep_seed{s}/g8/test-grpo"),
                        Path(f"outputs/grpo_group_sweep_seed{s}/g8/validation-report"),
                        Path(f"outputs/grpo_group_sweep_seed{s}/g8/test-report"),
                    ),
                },
                {
                    "label": "G=16",
                    "method": "grpo",
                    "seeds": list(SEEDS),
                    "paths": lambda s: (
                        [Path(f"outputs/grpo_group_sweep_seed{s}/g16/grpo")],
                        Path(f"outputs/grpo_group_sweep_seed{s}/g16/validation-grpo"),
                        Path(f"outputs/grpo_group_sweep_seed{s}/g16/test-grpo"),
                        Path(f"outputs/grpo_group_sweep_seed{s}/g16/validation-report"),
                        Path(f"outputs/grpo_group_sweep_seed{s}/g16/test-report"),
                    ),
                },
            ],
        ),
        (
            "exp6_grpo_beta_sweep",
            "六、GRPO KL 惩罚系数消融实验（lr=1e-4，β ∈ {0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.2}）",
            [
                {
                    "label": f"beta={b}" + (" (exp4)" if b == "0.04" else ""),
                    "method": "grpo",
                    "seeds": list(SEEDS),
                    "paths": (lambda b_val: (
                        (lambda s: (
                            [Path(f"outputs/grpo_lr_sweep_seed{s}/1e-4/grpo")],
                            Path(f"outputs/grpo_lr_sweep_seed{s}/1e-4/validation-grpo"),
                            Path(f"outputs/grpo_lr_sweep_seed{s}/1e-4/test-grpo"),
                            Path(f"outputs/grpo_lr_sweep_seed{s}/1e-4/validation-report"),
                            Path(f"outputs/grpo_lr_sweep_seed{s}/1e-4/test-report"),
                        ))
                        if b_val == "0.04"
                        else (lambda s: (
                            [Path(f"outputs/grpo_beta_sweep_seed{s}/{b_val}/grpo")],
                            Path(f"outputs/grpo_beta_sweep_seed{s}/{b_val}/validation-grpo"),
                            Path(f"outputs/grpo_beta_sweep_seed{s}/{b_val}/test-grpo"),
                            Path(f"outputs/grpo_beta_sweep_seed{s}/{b_val}/validation-report"),
                            Path(f"outputs/grpo_beta_sweep_seed{s}/{b_val}/test-report"),
                        ))
                    ))(b),
                }
                for b in ("0.0", "0.02", "0.04", "0.06", "0.08", "0.1", "0.2")
            ],
        ),
    ]


def mean_std(rows, col):
    vals = [r[col] for r in rows if r[col] is not None]
    if not vals:
        return None, None
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) > 1 else None
    return mean_v, std_v


def fmt_pct(mean_v, std_v, digits=2):
    if mean_v is None:
        return "—"
    if std_v is None:
        return f"{mean_v * 100:.{digits}f}%"
    return f"{mean_v * 100:.{digits}f}±{std_v * 100:.{digits}f}%"


def fmt_num(mean_v, std_v, digits=3):
    if mean_v is None:
        return "—"
    if std_v is None:
        return f"{mean_v:.{digits}f}"
    return f"{mean_v:.{digits}f}±{std_v:.{digits}f}"


def aggregate_group(exp_id, label, method, seed_rows):
    n = len(seed_rows)
    numeric_cols = [
        "train_gpu_hours",
        "train_wall_seconds",
        "peak_allocated_gib",
        "optimizer_steps",
        "alignment_generated_answers",
        "policy_training_tokens",
        "pair_count",
        "zero_variance_group_rate",
        "mixed_group_rate",
        "zero_advantage_updates",
        "mean_group_reward_std",
        "online_mean_reward",
        "mean_kl",
        "final_kl",
        "max_kl",
        "mean_clip_ratio",
        "mean_grad_norm",
        "final_rewards_chosen",
        "final_rewards_rejected",
        "final_rewards_margins",
        "val_greedy_pass_rate",
        "val_greedy_format_rate",
        "val_accuracy_when_valid",
        "val_sample_pass_at_1",
        "val_pass_at_4",
        "val_mean_completion_tokens",
        "val_truncation_rate",
        "test_greedy_pass_rate",
        "test_greedy_format_rate",
        "test_accuracy_when_valid",
        "test_sample_pass_at_1",
        "test_pass_at_4",
        "test_mean_completion_tokens",
        "test_truncation_rate",
        "test_delta_greedy_vs_sft_pp",
    ]
    out = {
        "experiment": exp_id,
        "label": label,
        "method": method,
        "n_seeds": n,
        "seeds": ",".join(str(r["seed"]) for r in seed_rows if r["seed"] is not None) or "fixed",
    }
    for col in numeric_cols:
        m, s = mean_std(seed_rows, col)
        out[f"{col}_mean"] = m
        out[f"{col}_std"] = s

    sigs = [r["test_sig_vs_sft"] for r in seed_rows if r["test_sig_vs_sft"] is not None]
    if sigs:
        pos = sum(1 for x in sigs if x > 0)
        neg = sum(1 for x in sigs if x < 0)
        if pos >= neg and pos > 0:
            out["test_sig_vs_sft_summary"] = f"+{pos}/{len(sigs)}"
        elif neg > 0:
            out["test_sig_vs_sft_summary"] = f"-{neg}/{len(sigs)}"
        else:
            out["test_sig_vs_sft_summary"] = f"0/{len(sigs)}"
    else:
        out["test_sig_vs_sft_summary"] = ""
    return out


def render_markdown(exp_titles, grouped_by_exp, audit):
    lines = [
        "# 最终实验结果总表（由原始预测与日志自动重建）",
        "",
        f"> 本文件由 `scripts/build_final_tables.py` 直接读取 `outputs/` 原始 `predictions.jsonl`、"
        f"`metrics.json`、`groups.jsonl` 与 `logs/` 训练日志自动生成（`VERIFIER_VERSION = {VERIFIER_VERSION}`）。",
        f"> **复算校验结果**：共独立复算 **{audit.total_predictions_verified:,}** 条原始预测回答，"
        f"验证器偏差 **{audit.verifier_mismatches}** 条；与各目录 `results.csv` 交叉比对 **{audit.csv_crosschecks}** 项指标，"
        f"偏差 **{audit.csv_mismatches}** 项。多随机种子（`42 / 43 / 44`）均报告样本标准差 `mean±std`。",
        "",
    ]

    for exp_id, title in exp_titles.items():
        rows = grouped_by_exp[exp_id]
        lines.append(f"## {title}")
        lines.append("")
        if exp_id == "exp4_grpo_lr_sweep":
            lines.append("| 配置 | 算力 (GPU-h) | Final KL | Val Greedy | Test Greedy | Test Fmt | Test Acc\\|Valid | Test P@1 | Test P@4 | Test Tok | Test Trunc | vs SFT 显著 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                lines.append(
                    f"| {r['label']} | {fmt_num(r['train_gpu_hours_mean'], r['train_gpu_hours_std'], 3)} | "
                    f"{fmt_num(r['final_kl_mean'], r['final_kl_std'], 4)} | "
                    f"{fmt_pct(r['val_greedy_pass_rate_mean'], r['val_greedy_pass_rate_std'])} | "
                    f"{fmt_pct(r['test_greedy_pass_rate_mean'], r['test_greedy_pass_rate_std'])} | "
                    f"{fmt_pct(r['test_greedy_format_rate_mean'], r['test_greedy_format_rate_std'])} | "
                    f"{fmt_pct(r['test_accuracy_when_valid_mean'], r['test_accuracy_when_valid_std'])} | "
                    f"{fmt_pct(r['test_sample_pass_at_1_mean'], r['test_sample_pass_at_1_std'])} | "
                    f"{fmt_pct(r['test_pass_at_4_mean'], r['test_pass_at_4_std'])} | "
                    f"{fmt_num(r['test_mean_completion_tokens_mean'], r['test_mean_completion_tokens_std'], 1)} | "
                    f"{fmt_pct(r['test_truncation_rate_mean'], r['test_truncation_rate_std'])} | "
                    f"{r['test_sig_vs_sft_summary'] or '—'} |"
                )
        elif exp_id == "exp5_grpo_group_sweep":
            lines.append("| 配置 | 算力 (GPU-h) | 零方差率 | 样本利用率 | 全零步 (/625) | 组内 std | Val Greedy | Test Greedy | Test Fmt | Test P@1 | Test P@4 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                lines.append(
                    f"| {r['label']} | {fmt_num(r['train_gpu_hours_mean'], r['train_gpu_hours_std'], 3)} | "
                    f"{fmt_pct(r['zero_variance_group_rate_mean'], r['zero_variance_group_rate_std'])} | "
                    f"{fmt_pct(r['mixed_group_rate_mean'], r['mixed_group_rate_std'])} | "
                    f"{fmt_num(r['zero_advantage_updates_mean'], r['zero_advantage_updates_std'], 1)} | "
                    f"{fmt_num(r['mean_group_reward_std_mean'], r['mean_group_reward_std_std'], 4)} | "
                    f"{fmt_pct(r['val_greedy_pass_rate_mean'], r['val_greedy_pass_rate_std'])} | "
                    f"{fmt_pct(r['test_greedy_pass_rate_mean'], r['test_greedy_pass_rate_std'])} | "
                    f"{fmt_pct(r['test_greedy_format_rate_mean'], r['test_greedy_format_rate_std'])} | "
                    f"{fmt_pct(r['test_sample_pass_at_1_mean'], r['test_sample_pass_at_1_std'])} | "
                    f"{fmt_pct(r['test_pass_at_4_mean'], r['test_pass_at_4_std'])} |"
                )
        elif exp_id == "exp6_grpo_beta_sweep":
            lines.append("| 配置 | 算力 (GPU-h) | Mean KL | Final KL | Val Greedy | Test Greedy | Test Fmt | Test Acc\\|Valid | Test P@1 | Test P@4 | Test Tok | Test Trunc |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                lines.append(
                    f"| {r['label']} | {fmt_num(r['train_gpu_hours_mean'], r['train_gpu_hours_std'], 3)} | "
                    f"{fmt_num(r['mean_kl_mean'], r['mean_kl_std'], 4)} | "
                    f"{fmt_num(r['final_kl_mean'], r['final_kl_std'], 4)} | "
                    f"{fmt_pct(r['val_greedy_pass_rate_mean'], r['val_greedy_pass_rate_std'])} | "
                    f"{fmt_pct(r['test_greedy_pass_rate_mean'], r['test_greedy_pass_rate_std'])} | "
                    f"{fmt_pct(r['test_greedy_format_rate_mean'], r['test_greedy_format_rate_std'])} | "
                    f"{fmt_pct(r['test_accuracy_when_valid_mean'], r['test_accuracy_when_valid_std'])} | "
                    f"{fmt_pct(r['test_sample_pass_at_1_mean'], r['test_sample_pass_at_1_std'])} | "
                    f"{fmt_pct(r['test_pass_at_4_mean'], r['test_pass_at_4_std'])} | "
                    f"{fmt_num(r['test_mean_completion_tokens_mean'], r['test_mean_completion_tokens_std'], 1)} | "
                    f"{fmt_pct(r['test_truncation_rate_mean'], r['test_truncation_rate_std'])} |"
                )
        else:
            lines.append("| 配置 | 算力 (GPU-h) | Val Greedy | Test Greedy | Test Fmt | Test Acc\\|Valid | Test P@1 | Test P@4 | Test Tok | Test Trunc | vs SFT 显著 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                gpu_str = "0" if r["method"] == "base" else fmt_num(r["train_gpu_hours_mean"], r["train_gpu_hours_std"], 3)
                lines.append(
                    f"| {r['label']} | {gpu_str} | "
                    f"{fmt_pct(r['val_greedy_pass_rate_mean'], r['val_greedy_pass_rate_std'])} | "
                    f"{fmt_pct(r['test_greedy_pass_rate_mean'], r['test_greedy_pass_rate_std'])} | "
                    f"{fmt_pct(r['test_greedy_format_rate_mean'], r['test_greedy_format_rate_std'])} | "
                    f"{fmt_pct(r['test_accuracy_when_valid_mean'], r['test_accuracy_when_valid_std'])} | "
                    f"{fmt_pct(r['test_sample_pass_at_1_mean'], r['test_sample_pass_at_1_std'])} | "
                    f"{fmt_pct(r['test_pass_at_4_mean'], r['test_pass_at_4_std'])} | "
                    f"{fmt_num(r['test_mean_completion_tokens_mean'], r['test_mean_completion_tokens_std'], 1)} | "
                    f"{fmt_pct(r['test_truncation_rate_mean'], r['test_truncation_rate_std'])} | "
                    f"{r['test_sig_vs_sft_summary'] or '—'} |"
                )
        lines.append("")

    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("outputs/final_tables"), help="Output directory for generated tables")
    args = cli.parse_args()

    audit = AuditContext()
    specs = build_experiment_specs()
    exp_titles = {}
    all_per_seed = []
    all_summary = []
    grouped_by_exp = {}

    for exp_id, title, configs in specs:
        exp_titles[exp_id] = title
        exp_summary_rows = []
        for cfg in configs:
            seed_rows = []
            for seed in cfg["seeds"]:
                train_dirs, val_eval_dir, test_eval_dir, val_report_dir, test_report_dir = cfg["paths"](seed)
                train_m = audit.read_train_metrics(cfg["method"], train_dirs)
                val_m = audit.evaluate_dir(val_eval_dir)
                test_m = audit.evaluate_dir(test_eval_dir)
                if val_report_dir is not None:
                    audit.crosscheck_results_csv(val_report_dir, cfg["method"], val_m, train_m)
                if test_report_dir is not None:
                    audit.crosscheck_results_csv(test_report_dir, cfg["method"], test_m, train_m)
                diff_pp, ci_lo, ci_hi, sig = read_bootstrap_vs_sft(test_report_dir, cfg["method"])

                row = {
                    "experiment": exp_id,
                    "label": cfg["label"],
                    "method": cfg["method"],
                    "seed": seed,
                    "train_dirs": ";".join(str(p) for p in train_dirs),
                    "val_eval_dir": str(val_eval_dir),
                    "test_eval_dir": str(test_eval_dir),
                    **train_m,
                    **{f"val_{k}": v for k, v in val_m.items()},
                    **{f"test_{k}": v for k, v in test_m.items()},
                    "test_delta_greedy_vs_sft_pp": diff_pp,
                    "test_ci95_low_vs_sft_pp": ci_lo,
                    "test_ci95_high_vs_sft_pp": ci_hi,
                    "test_sig_vs_sft": sig,
                }
                seed_rows.append(row)
                all_per_seed.append(row)

            agg = aggregate_group(exp_id, cfg["label"], cfg["method"], seed_rows)
            exp_summary_rows.append(agg)
            all_summary.append(agg)

        grouped_by_exp[exp_id] = exp_summary_rows
        write_csv(args.out / f"{exp_id}.csv", exp_summary_rows)

    write_csv(args.out / "all_runs_per_seed.csv", all_per_seed)
    write_csv(args.out / "final_summary.csv", all_summary)

    md_text = render_markdown(exp_titles, grouped_by_exp, audit)
    (args.out / "final_tables.md").write_text(md_text, encoding="utf-8")

    dump_json(
        args.out / "audit_manifest.json",
        {
            "verifier_version": VERIFIER_VERSION,
            "experiment_groups": list(exp_titles),
            "unique_eval_dirs_verified": len(audit.eval_cache),
            "total_predictions_verified": audit.total_predictions_verified,
            "verifier_mismatches": audit.verifier_mismatches,
            "results_csv_crosschecks": audit.csv_crosschecks,
            "results_csv_mismatches": audit.csv_mismatches,
            "generated_files": sorted(p.name for p in args.out.iterdir() if p.is_file()),
        },
    )

    print(
        f"Verified {audit.total_predictions_verified:,} predictions across {len(audit.eval_cache)} eval dirs "
        f"(verifier mismatches={audit.verifier_mismatches}, results.csv checks={audit.csv_crosschecks}, "
        f"mismatches={audit.csv_mismatches})."
    )
    print(f"Wrote final tables to {args.out}/")


if __name__ == "__main__":
    main()
