import csv
import random
from collections import Counter
from itertools import combinations

import numpy as np

from .common import dump_json, read_json, read_rows, score, write_rows


def predictions(path):
    rows = read_rows(path / "predictions.jsonl")
    result = {}
    for row in rows:
        mode = row["mode"]
        if mode not in {"greedy", "sample"}:
            raise ValueError(f"Unexpected decoding mode: {mode}")
        group = result.setdefault(row["id"], {"greedy": {}, "sample": {}})
        bucket = group[mode]
        index = row["sample_index"]
        if index in bucket:
            raise ValueError(f"Duplicate prediction for {row['id']}")
        bucket[index] = {**row, **score(row["completion"], row["gold"])}
    if not result or any(set(group["greedy"]) != {0} or not group["sample"] for group in result.values()):
        raise ValueError(f"Missing predictions in {path}")
    return result


def get_cost(run):
    phases = read_json(run / "metrics.json")["phases"]
    return (
        sum(p["gpu_hours"] for p in phases.values()),
        max(p["peak_allocated_gib"] for p in phases.values()),
        max(p["peak_reserved_gib"] for p in phases.values()),
        sum(p["wall_seconds"] for p in phases.values()),
    )


def prediction_metrics(group, ids, count):
    if sorted(group) != ids or any(set(item["sample"]) != set(range(count)) for item in group.values()):
        raise ValueError("Evaluations disagree on question coverage or sample count")
    greedy = [group[id_]["greedy"][0] for id_ in ids]
    sampled = [list(group[id_]["sample"].values()) for id_ in ids]
    all_rows = greedy + [completion for answers in sampled for completion in answers]
    success_counts = np.array([sum(row["reward"] for row in answers) for answers in sampled])
    values = np.column_stack(([row["reward"] for row in greedy], success_counts / count, success_counts > 0))
    correct, passed_one, passed_k = values.mean(axis=0)
    valid = sum(row["format_valid"] for row in greedy)
    scores = {
        "greedy_pass_rate": float(correct), "greedy_format_rate": valid / len(ids),
        "accuracy_when_valid": sum(row["reward"] for row in greedy) / valid if valid else None,
        "sample_pass_at_1": float(passed_one), f"pass_at_{count}": float(passed_k),
        "mean_completion_tokens": sum(row["generated_tokens"] for row in all_rows) / len(all_rows),
        "truncation_rate": sum(row["truncated"] for row in all_rows) / len(all_rows),
        "invalid_gold_questions": sum(row["gold_invalid"] for row in greedy),
    }
    return scores, values, all_rows


def aggregate(args, config):
    evaluations = {"sft": args.sft_eval, "dpo": args.dpo_eval, "grpo": args.grpo_eval}
    runs = {"sft": [args.sft_run], "dpo": [args.pairs, args.dpo_run], "grpo": [args.grpo_run]}
    eval_meta = {method: read_json(path / "metrics.json") for method, path in evaluations.items()}
    splits = {meta["split"] for meta in eval_meta.values()}
    sft_sha = read_json(args.sft_run / "metrics.json")["checkpoint_sha"]
    pair_metrics = read_json(args.pairs / "metrics.json")
    dpo_metrics = read_json(args.dpo_run / "metrics.json")
    grpo_metrics = read_json(args.grpo_run / "metrics.json")
    if len(splits) != 1 or pair_metrics["checkpoint_sha"] != sft_sha:
        raise ValueError("Evaluation slices or shared SFT do not match")
    if pair_metrics["question_ids"] != dpo_metrics["question_ids"] or dpo_metrics["question_ids"] != grpo_metrics["question_ids"]:
        raise ValueError("Compared branches use different alignment pools")
    for method, meta in eval_meta.items():
        expected = None if method == "sft" else read_json(runs[method][-1] / "metrics.json")["checkpoint_sha"]
        if meta["sft_sha"] != sft_sha or meta["method"] != method or meta["adapter_sha"] != expected:
            raise ValueError(f"Wrong evaluated checkpoint for {method}")

    groups = {method: predictions(path) for method, path in evaluations.items()}
    ids = sorted(groups["sft"])
    count = config["num_generations"]
    results, values = [], {}
    for method, group in groups.items():
        scores, values[method], all_rows = prediction_metrics(group, ids, count)
        costs = [get_cost(run) for run in runs[method]]
        method_metrics = read_json(runs[method][-1] / "metrics.json")
        sampling_metrics = pair_metrics if method == "dpo" else method_metrics
        results.append({
            "method": method, "seed": method_metrics["seed"], "split": next(iter(splits)), "questions": len(ids),
            **scores,
            "alignment_generated_answers": sampling_metrics.get("generated_answers", 0),
            "alignment_generated_tokens": sampling_metrics.get("generated_tokens", 0),
            "optimizer_steps": method_metrics["optimizer_steps"],
            "policy_training_tokens": method_metrics["policy_training_tokens"],
            "train_gpu_hours": sum(cost[0] for cost in costs),
            "train_wall_seconds": sum(cost[3] for cost in costs),
            "peak_allocated_gib": max(cost[1] for cost in costs),
            "peak_reserved_gib": max(cost[2] for cost in costs),
        })
        write_rows(args.out / f"{method}_rescored.jsonl", all_rows)
    with (args.out / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    draws = np.random.default_rng(config["eval_seed"]).integers(len(ids), size=(2000, len(ids)))
    intervals = {}
    for left, right in combinations(values, 2):
        delta = 100 * (values[right] - values[left])
        intervals[f"{right}-{left}"] = {
            metric: {
                "difference_pp": float(delta[:, col].mean()),
                "ci95_pp": np.percentile(delta[:, col][draws].mean(axis=1), [2.5, 97.5]).tolist(),
            }
            for col, metric in enumerate(("greedy_pass_rate", "sample_pass_at_1", f"pass_at_{count}"))
        }
    dump_json(args.out / "paired_bootstrap.json", intervals)

    histogram = grpo_metrics["group_reward_histogram"]
    grpo_group_size = grpo_metrics.get("num_generations") or (
        grpo_metrics["generated_answers"] // grpo_metrics["group_count"]
        if grpo_metrics.get("group_count") else count
    )
    def relative_gap(key):
        smaller, larger = sorted(row[key] for row in results if row["method"] != "sft")
        return (larger - smaller) / smaller if smaller else None

    dump_json(args.out / "comparison.json", {
        "dpo_pair_count": pair_metrics["pair_count"], "dpo_mixed_group_rate": pair_metrics["mixed_group_rate"],
        "grpo_group_count": grpo_metrics["group_count"], "grpo_num_generations": grpo_group_size,
        "grpo_reward_histogram": histogram,
        "grpo_zero_variance_rate": (histogram.get("0", 0) + histogram.get(str(grpo_group_size), 0)) / grpo_metrics["group_count"],
        "relative_wall_time_gap": relative_gap("train_wall_seconds"),
        "relative_gpu_hour_gap": relative_gap("train_gpu_hours"),
    })
    if next(iter(splits)) == "validation":
        for method in ("dpo", "grpo"):
            metrics = dpo_metrics if method == "dpo" else grpo_metrics
            if not metrics.get("validation_steps"):
                continue
            curve = []
            checkpoints = [(step, runs[method][-1] / f"validation-step-{step}") for step in metrics["validation_steps"]]
            checkpoints.append((metrics["optimizer_steps"], evaluations[method]))
            for step, path in checkpoints:
                scores, _, _ = prediction_metrics(predictions(path), ids, count)
                seconds = read_json(path / "metrics.json")["phases"]["evaluation"]["wall_seconds"]
                curve.append({"step": step, "validation_seconds": seconds, **scores})
            with (args.out / f"{method}_validation.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(curve[0]))
                writer.writeheader()
                writer.writerows(curve)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axis = plt.subplots()
        for result in results:
            axis.scatter(result["train_gpu_hours"], result["greedy_pass_rate"], label=result["method"])
        axis.set(xlabel="GPU hours (SFT cost shown separately)", ylabel="Validation greedy pass rate")
        axis.legend()
        fig.savefig(args.out / "validation_cost.png", bbox_inches="tight")
        plt.close(fig)

        online = read_rows(args.grpo_run / "groups.jsonl")
        window = 40
        windows = [online[i:i + window] for i in range(0, len(online), window)]
        fig, axis = plt.subplots()
        axis.plot([bucket[-1]["step"] for bucket in windows],
                  [sum(0 < row["correct_count"] < len(row["completions"]) for row in bucket) / len(bucket)
                   for bucket in windows])
        axis.set(xlabel="Optimizer step", ylabel="Mixed reward group rate (40-question windows)", ylim=(0, 1))
        fig.savefig(args.out / "grpo_mixed_groups.png", bbox_inches="tight")
        plt.close(fig)


def audit_export(args, config):
    rng = random.Random(config["eval_seed"])
    records = []
    for method, path in (("sft", args.sft_eval), ("dpo", args.dpo_eval), ("grpo", args.grpo_eval)):
        rows = [item["greedy"][0] for item in predictions(path).values()]
        for row in rng.sample(rows, args.per_method):
            records.append({"method": method, "id": row["id"], "question": row["question"],
                            "completion": row["completion"], "reward": row["reward"]})
    rng.shuffle(records)
    private = []
    with (args.out / "blind.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["audit_id", "question", "completion", "math_correct", "reasoning_supports_answer", "format_valid", "notes"])
        for index, row in enumerate(records, 1):
            key = f"audit-{index:04}"
            writer.writerow([key, row["question"], row["completion"], "", "", "", ""])
            private.append({"audit_id": key, **row})
    write_rows(args.out / "private_key.jsonl", private)


def audit_score(args, config):
    private = {row["audit_id"]: row for row in read_rows(args.key)}
    with args.annotations.open(encoding="utf-8-sig", newline="") as stream:
        annotations = list(csv.DictReader(stream))
    if len(annotations) != len(private) or {row["audit_id"] for row in annotations} != private.keys():
        raise ValueError("Annotation IDs must match the complete blind sample")
    counts = {method: Counter() for method in ("sft", "dpo", "grpo")}
    review = []
    for row in annotations:
        truth, reasoning, format_valid = (row[field].strip() for field in
                                          ("math_correct", "reasoning_supports_answer", "format_valid"))
        if any(value not in {"0", "1"} for value in (truth, reasoning, format_valid)):
            raise ValueError(f"Give each audit label as 0 or 1: {row['audit_id']}")
        entry = private[row["audit_id"]]
        predicted, expected = entry["reward"], int(truth)
        cell = {(1, 1): "TP", (1, 0): "FP", (0, 1): "FN", (0, 0): "TN"}[(predicted, expected)]
        totals = counts[entry["method"]]
        totals[cell] += 1
        totals["positive_reward_with_unsupported_reasoning"] += predicted == 1 and reasoning == "0"
        if cell in {"FP", "FN"} or (predicted == 1 and reasoning == "0"):
            review.append({**entry, "confusion_cell": cell, **row})
    summary = {}
    for method, totals in counts.items():
        tp, fp, fn, tn = (totals[cell] for cell in ("TP", "FP", "FN", "TN"))
        n = tp + fp + fn + tn
        summary[method] = {
            "TP": tp, "FP": fp, "FN": fn, "TN": tn, "reviewed": n,
            "error_rate": (fp + fn) / n, "agreement": (tp + tn) / n,
            "unsupported_reasoning_given_reward_one": totals["positive_reward_with_unsupported_reasoning"] / (tp + fp)
            if tp + fp else None,
        }
    dump_json(args.out / "audit.json", summary)
    write_rows(args.out / "cases.jsonl", review)
