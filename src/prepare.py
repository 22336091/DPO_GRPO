import hashlib
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .common import CALCULATOR, VERIFIER_VERSION, dump_json, file_hash, parse_answer, prompt_for, write_rows


def question_hash(question):
    normalized = " ".join(unicodedata.normalize("NFKC", question).split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def prepare(args, config):
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    api = HfApi()
    model_sha = api.model_info(config["model"], revision=args.model_revision).sha
    data_sha = api.dataset_info(config["dataset"], revision=args.dataset_revision).sha
    model_dir = Path(snapshot_download(
        config["model"], revision=model_sha,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE*"],
    ))
    raw = load_dataset(config["dataset"], config["dataset_config"], revision=data_sha)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if len(raw["train"]) != 7473 or len(raw["test"]) != 1319:
        raise ValueError("Expected the official GSM8K main split sizes")
    destination = args.data
    destination.mkdir(parents=True, exist_ok=False)

    def rows(split):
        for index, example in enumerate(raw[split]):
            question = example["question"] or ""
            yield {
                "id": f"{data_sha}:{split}:{index}",
                "question": question,
                "question_sha": question_hash(question),
                "raw_answer": example["answer"] or "",
            }

    test = list(rows("test"))
    test_hashes = {row["question_sha"] for row in test}
    groups = defaultdict(list)
    excluded = []
    coverage = Counter()
    for row in rows("train"):
        value, error = parse_answer(row["raw_answer"])
        coverage["valid" if error is None else error] += 1
        if not row["question"].strip() or error:
            excluded.append({**row, "reason": error or "empty_question"})
        elif row["question_sha"] in test_hashes:
            excluded.append({**row, "reason": "duplicate_of_test_question"})
        else:
            row["gold"] = format(value, "f")
            reasoning = CALCULATOR.sub("", "\n".join(row["raw_answer"].rstrip().splitlines()[:-1])).strip()
            row["completion"] = (reasoning + "\n" if reasoning else "") + f"#### {row['gold']}"
            groups[row["question_sha"]].append(row)
    eligible = []
    for group in groups.values():
        if len({parse_answer(row["raw_answer"])[0] for row in group}) > 1:
            excluded.extend({**row, "reason": "conflicting_labels"} for row in group)
        else:
            eligible.append(group[0])
            excluded.extend({**row, "reason": "duplicate_train_question"} for row in group[1:])

    rng = random.Random(config["split_seed"])
    rng.shuffle(eligible)
    validation_end = config["validation_size"]
    alignment_end = validation_end + config["alignment_size"]
    sft_end = alignment_end + config["sft_size"]
    if len(eligible) < sft_end:
        write_rows(destination / "excluded.jsonl", excluded)
        raise ValueError(f"Need {sft_end} eligible train rows, found {len(eligible)}")

    splits = {
        "validation": eligible[:validation_end],
        "alignment": eligible[validation_end:alignment_end],
        "sft": eligible[alignment_end:sft_end],
        "unused": eligible[sft_end:],
        "test": test,
        "excluded": excluded,
    }
    lengths = {}
    for name in ("validation", "alignment", "sft"):
        split = splits[name]
        prompts = tokenizer([prompt_for(row["question"]) for row in split], add_special_tokens=False)["input_ids"]
        completions = tokenizer([row["completion"] for row in split], add_special_tokens=False)["input_ids"]
        lengths[name] = {}
        for key, sequences in (("prompt", prompts), ("supervised_completion", completions)):
            ordered = sorted(map(len, sequences))
            lengths[name][key] = {f"p{p}": ordered[(len(ordered) - 1) * p // 100] for p in (50, 90, 95, 99, 100)}

    for name, split in splits.items():
        if name in {"alignment", "validation"}:
            split = [{k: row[k] for k in ("id", "question", "question_sha", "gold")} for row in split]
        if name == "unused":
            split = [{k: row[k] for k in ("id", "question_sha")} for row in split]
        write_rows(destination / f"{name}.jsonl", split)
    write_rows(destination / "sft_review.jsonl", random.Random(config["split_seed"]).sample(
        splits["sft"], min(50, len(splits["sft"]))
    ))
    dump_json(destination / "manifest.json", {
        "model": config["model"], "model_revision": model_sha, "model_dir": str(model_dir),
        "model_license": "Apache-2.0", "dataset": config["dataset"], "dataset_revision": data_sha,
        "dataset_config": config["dataset_config"], "dataset_license": "MIT",
        "model_files": {f.name: file_hash(f) for f in sorted(model_dir.iterdir()) if f.is_file()},
        "split_files": {name: file_hash(destination / f"{name}.jsonl") for name in splits},
        "counts": {name: len(split) for name, split in splits.items()},
        "excluded_reasons": dict(Counter(row["reason"] for row in excluded)),
        "gold_parse_counts": dict(coverage), "token_lengths": lengths,
        "split_seed": config["split_seed"], "verifier_version": VERIFIER_VERSION,
        "prepare_sha256": file_hash(__file__),
    })
