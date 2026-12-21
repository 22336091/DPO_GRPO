"""Evaluate the unfinetuned Qwen2.5-0.5B base model under 0-shot and 4-shot settings.

The 4-shot demonstrations are deterministically selected from data/gsm8k/unused.jsonl
(disjoint from sft, alignment, validation, and test splits) and formatted with the same
calculator-cleaned completion template used for SFT.
"""
import argparse
import csv
import os
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.common import (
    CALCULATOR,
    dump_json,
    file_hash,
    parse_answer,
    read_json,
    read_rows,
    score,
    write_rows,
)
from src.parallel import gpu_list
from src.prepare import question_hash

DEFAULT_DATA = Path("data/gsm8k")
DEFAULT_OUT = Path("outputs/base")
ZERO_SHOT_CONFIG = Path("configs/main.json")
FOUR_SHOT_CONFIG = Path("configs/base_4shot.json")
MAIN_SEEDS = (42, 43, 44)


def log_dir(run):
    return Path("logs") / run.relative_to("outputs")


def completed(run, stage):
    return (log_dir(run) / stage / "summary.json").exists()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main_dir(seed):
    return Path("outputs/main") if seed == 42 else Path(f"outputs/main_seed{seed}")


def verify_4shot_config(main_cfg, cfg):
    expected = {**main_cfg, "eval_generation_questions_per_batch": 16}
    if cfg != expected:
        raise ValueError(
            f"{FOUR_SHOT_CONFIG} must match {ZERO_SHOT_CONFIG} outside eval_generation_questions_per_batch"
        )


def load_raw_gsm8k_train(manifest):
    """Load the pinned GSM8K train split offline from the local Hugging Face cache."""
    from datasets import Dataset, load_dataset

    hf_home = Path(os.environ.setdefault("HF_HOME", str((Path.cwd() / ".cache/huggingface").resolve())))
    rev = manifest["dataset_revision"]
    cfg_name = manifest["dataset_config"]

    arrow = hf_home / "datasets" / "openai___gsm8k" / cfg_name / "0.0.0" / rev / "gsm8k-train.arrow"
    if arrow.exists():
        return Dataset.from_file(str(arrow))

    parquet = hf_home / "hub" / "datasets--openai--gsm8k" / "snapshots" / rev / cfg_name / "train-00000-of-00001.parquet"
    if parquet.exists():
        return Dataset.from_parquet(str(parquet))

    return load_dataset(manifest["dataset"], cfg_name, revision=rev, split="train")


def verify_unused_disjoint(data_dir, unused_rows):
    unused_ids = {row["id"] for row in unused_rows}
    unused_shas = {row["question_sha"] for row in unused_rows}
    for split in ("sft", "alignment", "validation", "test"):
        rows = read_rows(data_dir / f"{split}.jsonl")
        if unused_ids & {row["id"] for row in rows}:
            raise ValueError(f"unused.jsonl overlaps with {split}.jsonl by ID")
        if unused_shas & {row["question_sha"] for row in rows}:
            raise ValueError(f"unused.jsonl overlaps with {split}.jsonl by question_sha")


def build_few_shot_examples(data_dir, target_path, shot_indices):
    manifest = read_json(data_dir / "manifest.json")
    unused_path = data_dir / "unused.jsonl"
    if file_hash(unused_path) != manifest["split_files"]["unused"]:
        raise ValueError(f"Unused split has changed since preparation: {unused_path}")
    unused_rows = read_rows(unused_path)
    if len(unused_rows) != manifest["counts"]["unused"]:
        raise ValueError(f"Unexpected unused count: {len(unused_rows)} != {manifest['counts']['unused']}")
    verify_unused_disjoint(data_dir, unused_rows)

    selected = []
    for idx in shot_indices:
        if not 0 <= idx < len(unused_rows):
            raise ValueError(f"Shot index {idx} out of range [0, {len(unused_rows)})")
        selected.append(unused_rows[idx])
    if len({row["id"] for row in selected}) != len(selected):
        raise ValueError("Duplicate indices in --shot-indices")

    if target_path.exists():
        existing = read_rows(target_path)
        if [row["id"] for row in existing] != [row["id"] for row in selected]:
            raise ValueError(
                f"Existing {target_path} does not match requested --shot-indices {shot_indices}. "
                "Use a new --out directory or pass matching --shot-indices."
            )
        for row, ref in zip(existing, selected):
            if row["question_sha"] != ref["question_sha"] or question_hash(row["question"]) != ref["question_sha"]:
                raise ValueError(f"Few-shot example hash mismatch in {target_path}: {row['id']}")
            if score(row["completion"], row["gold"])["reward"] != 1:
                raise ValueError(f"Few-shot example fails verifier in {target_path}: {row['id']}")
        return existing

    raw_train = load_raw_gsm8k_train(manifest)
    rev = manifest["dataset_revision"]
    examples = []
    for ref in selected:
        prefix, split_name, raw_idx_s = ref["id"].rsplit(":", 2)
        if prefix != rev or split_name != "train":
            raise ValueError(f"Unexpected unused ID format: {ref['id']}")
        raw_row = raw_train[int(raw_idx_s)]
        question = raw_row["question"] or ""
        raw_answer = raw_row["answer"] or ""
        if question_hash(question) != ref["question_sha"]:
            raise ValueError(f"Question hash mismatch while restoring {ref['id']}")
        value, error = parse_answer(raw_answer)
        if error is not None or value is None:
            raise ValueError(f"Invalid gold answer in unused example {ref['id']}: {error}")
        gold = format(value, "f")
        reasoning = CALCULATOR.sub("", "\n".join(raw_answer.rstrip().splitlines()[:-1])).strip()
        completion = (reasoning + "\n" if reasoning else "") + f"#### {gold}"
        if score(completion, gold)["reward"] != 1:
            raise ValueError(f"Cleaned completion fails verifier for {ref['id']}")
        examples.append({
            "id": ref["id"],
            "unused_index": shot_indices[len(examples)],
            "question_sha": ref["question_sha"],
            "question": question,
            "gold": gold,
            "completion": completion,
        })

    target_path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(target_path, examples)
    return examples


def load_predictions_by_question(pred_dir):
    rows = read_rows(pred_dir / "predictions.jsonl")
    by_q = defaultdict(lambda: {"greedy": None, "sample": []})
    for row in rows:
        rescored = {**row, **score(row["completion"], row["gold"])}
        if row["mode"] == "greedy":
            if by_q[row["id"]]["greedy"] is not None:
                raise ValueError(f"Duplicate greedy prediction for {row['id']} in {pred_dir}")
            by_q[row["id"]]["greedy"] = rescored
        else:
            by_q[row["id"]]["sample"].append(rescored)
    return by_q


def summarize_eval_dir(label, pred_dir, count=4):
    by_q = load_predictions_by_question(pred_dir)
    ids = sorted(by_q)
    greedy = [by_q[qid]["greedy"] for qid in ids]
    sampled = [by_q[qid]["sample"] for qid in ids]
    if any(g is None or len(s) != count for g, s in zip(greedy, sampled)):
        raise ValueError(f"Incomplete predictions in {pred_dir}")
    all_rows = greedy + [row for answers in sampled for row in answers]

    valid = sum(row["format_valid"] for row in greedy)
    correct = sum(row["reward"] for row in greedy)
    p1 = sum(sum(row["reward"] for row in answers) / count for answers in sampled) / len(ids)
    pk = sum(any(row["reward"] for row in answers) for answers in sampled) / len(ids)
    err_counts = Counter(row["error"] for row in greedy if not row["format_valid"])
    stopped_rows = [row["stopped_on_stop_string"] for row in all_rows if "stopped_on_stop_string" in row]

    meta = read_json(pred_dir / "metrics.json")
    ev = meta["phases"]["evaluation"]
    return {
        "label": label,
        "split": meta["split"],
        "questions": len(ids),
        "few_shot_count": meta.get("few_shot_count", 0),
        "greedy_pass_rate": correct / len(ids),
        "greedy_format_rate": valid / len(ids),
        "accuracy_when_valid": correct / valid if valid else 0.0,
        "sample_pass_at_1": p1,
        f"pass_at_{count}": pk,
        "mean_completion_tokens": sum(row["generated_tokens"] for row in all_rows) / len(all_rows),
        "truncation_rate": sum(row["truncated"] for row in all_rows) / len(all_rows),
        "stopped_on_stop_string_rate": (sum(stopped_rows) / len(stopped_rows)) if stopped_rows else 0.0,
        "greedy_missing_answer_line": err_counts["missing_answer_line"],
        "greedy_invalid_number": err_counts["invalid_number"],
        "greedy_answer_not_last": err_counts["answer_not_last"],
        "greedy_multiple_answer_lines": err_counts["multiple_answer_lines"],
        "eval_wall_seconds": ev["wall_seconds"],
        "eval_gpu_hours": ev["gpu_hours"],
        "peak_allocated_gib": ev["peak_allocated_gib"],
        "peak_reserved_gib": ev["peak_reserved_gib"],
    }, by_q


def paired_bootstrap(by_q_left, by_q_right, count=4, seed=43, draws=2000):
    ids = sorted(by_q_left)
    if sorted(by_q_right) != ids:
        raise ValueError("Mismatched question IDs in paired bootstrap")
    deltas = {"greedy_pass_rate": [], "sample_pass_at_1": [], f"pass_at_{count}": [], "greedy_format_rate": []}
    for qid in ids:
        gl, sl = by_q_left[qid]["greedy"], by_q_left[qid]["sample"]
        gr, sr = by_q_right[qid]["greedy"], by_q_right[qid]["sample"]
        deltas["greedy_pass_rate"].append(100.0 * (gr["reward"] - gl["reward"]))
        deltas["sample_pass_at_1"].append(
            100.0 * (sum(x["reward"] for x in sr) / count - sum(x["reward"] for x in sl) / count)
        )
        deltas[f"pass_at_{count}"].append(
            100.0 * (int(any(x["reward"] for x in sr)) - int(any(x["reward"] for x in sl)))
        )
        deltas["greedy_format_rate"].append(100.0 * (int(gr["format_valid"]) - int(gl["format_valid"])))

    rng = random.Random(seed)
    n = len(ids)
    indices = [[rng.randrange(n) for _ in range(n)] for _ in range(draws)]
    result = {}
    for metric, arr in deltas.items():
        diff = sum(arr) / n
        boots = sorted(sum(arr[i] for i in idx_row) / n for idx_row in indices)
        lo, hi = boots[int(0.025 * draws)], boots[int(0.975 * draws)]
        result[metric] = {"difference_pp": diff, "ci95_pp": [lo, hi]}
    return result


def summarize_split(out_root, split, eval_seed=43, count=4):
    rows = []
    eval_maps = {}
    for label, subdir in (("base-0shot", f"{split}-base-0shot"), ("base-4shot", f"{split}-base-4shot")):
        path = out_root / subdir
        if (path / "predictions.jsonl").exists() and (path / "metrics.json").exists():
            summary_row, by_q = summarize_eval_dir(label, path, count=count)
            rows.append(summary_row)
            eval_maps[label] = by_q

    if not rows:
        return None

    # Include main SFT (3 seeds + mean) as direct reference if available
    sft_rows = []
    sft_maps = {}
    for seed in MAIN_SEEDS:
        sft_dir = main_dir(seed) / f"{split}-sft"
        if (sft_dir / "predictions.jsonl").exists() and (sft_dir / "metrics.json").exists():
            srow, by_q = summarize_eval_dir(f"sft-seed{seed}", sft_dir, count=count)
            sft_rows.append(srow)
            sft_maps[seed] = by_q
            rows.append(srow)

    if len(sft_rows) == len(MAIN_SEEDS):
        mean_row = {
            "label": "sft-3seed-mean",
            "split": split,
            "questions": sft_rows[0]["questions"],
            "few_shot_count": 0,
        }
        for key in rows[0]:
            if key in mean_row:
                continue
            mean_row[key] = statistics.mean(r[key] for r in sft_rows)
        rows.append(mean_row)

    csv_path = out_root / f"comparison_{split}.csv"
    write_csv(csv_path, rows)

    intervals = {}
    if "base-0shot" in eval_maps and "base-4shot" in eval_maps:
        intervals["base-4shot-base-0shot"] = paired_bootstrap(
            eval_maps["base-0shot"], eval_maps["base-4shot"], count=count, seed=eval_seed
        )
    for base_label in ("base-0shot", "base-4shot"):
        if base_label not in eval_maps:
            continue
        for seed, smap in sft_maps.items():
            intervals[f"sft-seed{seed}-{base_label}"] = paired_bootstrap(
                eval_maps[base_label], smap, count=count, seed=eval_seed
            )
    if intervals:
        dump_json(out_root / f"paired_bootstrap_{split}.json", intervals)
    return csv_path


def run_eval_stage(config_path, out_root, stage_name, split, gpus, data_dir, allow_test, few_shot_path=None):
    if completed(out_root, stage_name):
        print(f"{stage_name}: already completed, skipping", flush=True)
        return
    command = [
        sys.executable, "-m", "src", "--config", str(config_path),
        "evaluate", "--gpus", gpus, "--data", str(data_dir),
        "--method", "base", "--split", split,
        "--out", str(out_root / stage_name),
    ]
    if few_shot_path is not None:
        command.extend(["--few-shot", str(few_shot_path)])
    if allow_test and split == "test":
        command.append("--allow-test")
    print(f"Running {stage_name} (config={config_path}, few_shot={few_shot_path})", flush=True)
    subprocess.run(command, check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DEFAULT_DATA)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    cli.add_argument("--gpus", type=gpu_list, default="0,1,2,3")
    cli.add_argument("--shots", nargs="+", type=int, choices=(0, 4), default=[0, 4])
    cli.add_argument("--shot-indices", nargs=4, type=int, default=[0, 1, 2, 3],
                     help="Zero-based row indices in data/gsm8k/unused.jsonl for 4-shot examples")
    cli.add_argument("--allow-test", action="store_true", help="Also evaluate frozen official test split")
    cli.add_argument("--prepare-only", action="store_true", help="Only extract and verify 4-shot examples from unused.jsonl")
    cli.add_argument("--report-only", action="store_true", help="Only rebuild comparison tables from completed outputs")
    args = cli.parse_args()

    os.environ.setdefault("HF_HOME", str((Path.cwd() / ".cache/huggingface").resolve()))
    main_cfg = read_json(ZERO_SHOT_CONFIG)
    four_cfg = read_json(FOUR_SHOT_CONFIG)
    verify_4shot_config(main_cfg, four_cfg)

    few_shot_path = args.out / "few_shot_4.jsonl"
    if not args.report_only and (4 in args.shots or args.prepare_only):
        examples = build_few_shot_examples(args.data, few_shot_path, args.shot_indices)
        print(f"Verified 4-shot demonstrations from {args.data / 'unused.jsonl'} -> {few_shot_path}:")
        for idx, item in enumerate(examples, 1):
            print(f"  shot {idx}: id={item['id']} gold={item['gold']} chars={len(item['question']) + len(item['completion'])}")
        if args.prepare_only:
            return

    if not args.report_only:
        args.out.mkdir(parents=True, exist_ok=True)
        splits = ["validation", "test"] if args.allow_test else ["validation"]
        for split in splits:
            if 0 in args.shots:
                run_eval_stage(
                    ZERO_SHOT_CONFIG, args.out, f"{split}-base-0shot",
                    split, args.gpus, args.data, args.allow_test, few_shot_path=None,
                )
            if 4 in args.shots:
                run_eval_stage(
                    FOUR_SHOT_CONFIG, args.out, f"{split}-base-4shot",
                    split, args.gpus, args.data, args.allow_test, few_shot_path=few_shot_path,
                )
            summarize_split(args.out, split, eval_seed=main_cfg["eval_seed"], count=main_cfg["num_generations"])
    elif not args.out.exists():
        print(f"Skipping missing {args.out} in --report-only mode (configs verified)")
        return

    for split in ("validation", "test"):
        table = summarize_split(args.out, split, eval_seed=main_cfg["eval_seed"], count=main_cfg["num_generations"])
        if table:
            print(f"=== {split.capitalize()} Base (0-shot / 4-shot) vs SFT Comparison ===")
            print(table.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
