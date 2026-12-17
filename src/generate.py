import random
from collections import Counter
from time import perf_counter

from peft import PeftModel
from transformers import set_seed

from . import parallel
from .common import checkpoint_hash, dump_json, prompt_for, write_row
from .runtime import check_prompt_lengths, generate, gold_for, measure, model_at, precision, tokenizer_at


def batch_groups(out, model, tokenizer, rows, config, count, sample, *, stage):
    # Older run configurations shared one batch size for sampling and evaluation.
    batch_size = config.get(f"{stage}_generation_questions_per_batch", config.get("generation_questions_per_batch"))
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"{stage}_generation_questions_per_batch must be a positive integer")
    local = rows[parallel.rank()::parallel.world_size()]
    name = "sample" if sample else "greedy"
    with parallel.shard(out, name).open("w", encoding="utf-8") as stream:
        for start in range(0, len(local), batch_size):
            batch = local[start:start + batch_size]
            groups = generate(model, tokenizer, batch, config, count, sample)
            for row, answers in zip(batch, groups, strict=True):
                if len(answers) != count:
                    raise ValueError(f"Unexpected generation count for {row['id']}")
                write_row(stream, {"id": row["id"], "answers": answers})
    parallel.barrier()
    if parallel.rank() != 0:
        return iter(())
    groups = parallel.interleave(out, name, (row["id"] for row in rows))
    return ((row, group["answers"]) for row, group in zip(rows, groups, strict=True))


def sample_pairs(args, config, rows):
    dtype = precision()
    set_seed(config["seed"] + parallel.rank())
    rng = random.Random(config["seed"])
    tokenizer = tokenizer_at(args.sft)
    check_prompt_lengths(rows, tokenizer, config["max_prompt_length"])
    root_sha = checkpoint_hash(args.sft)
    stats = {"checkpoint_sha": root_sha, "question_count": len(rows), "phases": {}}
    count = config["num_generations"]
    histogram = Counter()
    pairs = []
    generated_tokens = truncated = negative_bad_format = length_delta = 0
    pairing_seconds = 0.0
    model = model_at(args.sft, tokenizer, dtype).cuda().eval()
    with measure(stats["phases"], "offline_sampling_scoring_pairing"):
        groups = batch_groups(args.out, model, tokenizer, rows, config, count, True, stage="dpo")
        if parallel.rank() != 0:
            return
        with (args.out / "candidates.jsonl").open("w", encoding="utf-8") as candidates, \
             (args.out / "pairs.jsonl").open("w", encoding="utf-8") as destination:
            for row, answers in groups:
                for index, answer in enumerate(answers):
                    answer["candidate_id"] = f"{row['id']}:{index}"
                    generated_tokens += answer["generated_tokens"]
                    truncated += answer["truncated"]
                    write_row(candidates, {"id": row["id"], "gold": row["gold"], **answer})
                pairing_started = perf_counter()
                positive = [answer for answer in answers if answer["reward"]]
                negative = [answer for answer in answers if not answer["reward"]]
                histogram[len(positive)] += 1
                if positive and negative:
                    chosen, rejected = rng.choice(positive), rng.choice(negative)
                    length_delta += chosen["generated_tokens"] - rejected["generated_tokens"]
                    negative_bad_format += not rejected["format_valid"]
                    pair = {
                        "id": row["id"], "prompt": prompt_for(row["question"]), "gold": row["gold"],
                        "chosen": chosen["completion"], "rejected": rejected["completion"],
                        "chosen_ids": chosen["token_ids"], "rejected_ids": rejected["token_ids"],
                        "candidate_ids": [chosen["candidate_id"], rejected["candidate_id"]],
                        "rewards": [1, 0], "seed": config["seed"], "checkpoint_sha": root_sha,
                    }
                    pairs.append(pair)
                    write_row(destination, pair)
                pairing_seconds += perf_counter() - pairing_started
    with (args.out / "pair_review.jsonl").open("w", encoding="utf-8") as stream:
        for row in rng.sample(pairs, min(50, len(pairs))):
            write_row(stream, row)
    stats.update(
        question_ids=[row["id"] for row in rows], pair_count=len(pairs),
        cpu_pairing_wall_seconds=pairing_seconds,
        mixed_group_rate=len(pairs) / len(rows), group_reward_histogram=histogram,
        generated_answers=len(rows) * count, generated_tokens=generated_tokens, truncated=truncated,
        mean_chosen_minus_rejected_tokens=length_delta / len(pairs) if pairs else None,
        rejected_invalid_format_rate=negative_bad_format / len(pairs) if pairs else None,
    )
    dump_json(args.out / "metrics.json", stats)


def evaluate(args, config, rows):
    dtype = precision()
    tokenizer = tokenizer_at(args.sft)
    model = model_at(args.sft, tokenizer, dtype).cuda()
    sft_sha = checkpoint_hash(args.sft)
    adapter_sha = None
    if args.adapter:
        from .common import read_json

        adapter_sha = checkpoint_hash(args.adapter)
        training = read_json(args.adapter.parent / "metrics.json")
        if training["parent_sha"] != sft_sha or training["method"] != args.method:
            raise ValueError("Adapter method or SFT parent does not match")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    stats = {"split": args.split, "method": args.method, "sft_sha": sft_sha,
             "adapter_sha": adapter_sha, "phases": {}}

    with measure(stats["phases"], "evaluation"):
        for mode, count in (("greedy", 1), ("sample", config["num_generations"])):
            set_seed(config["eval_seed"] + parallel.rank())
            groups = batch_groups(args.out, model, tokenizer, rows, config, count, mode == "sample", stage="eval")
            if parallel.rank() != 0:
                continue
            with (args.out / "predictions.jsonl").open("a", encoding="utf-8") as stream:
                for row, completions in groups:
                    for index, completion in enumerate(completions):
                        write_row(stream, {
                            "id": row["id"], "question": row["question"], "gold": gold_for(row),
                            "mode": mode, "sample_index": index, **completion,
                        })
    if parallel.rank() == 0:
        dump_json(args.out / "metrics.json", stats)
