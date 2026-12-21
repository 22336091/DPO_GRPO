from contextlib import contextmanager
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from . import parallel
from .common import parse_answer, prompt_for, score


def precision():
    if not torch.cuda.is_available() or torch.cuda.device_count() != parallel.world_size():
        raise RuntimeError("Select one GPU per worker with --gpus")
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def tokenizer_at(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = "left"
    tokenizer.clean_up_tokenization_spaces = False
    return tokenizer


def model_at(path, tokenizer, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa",
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model


def gold_for(row):
    if "gold" in row:
        return row["gold"]
    value, _ = parse_answer(row["raw_answer"])
    return format(value, "f") if value is not None else None


def record_completion(tokenizer, ids, gold, limit, stop_strings=None):
    eos = tokenizer.eos_token_id
    ended = eos in ids
    if ended:
        ids = ids[:ids.index(eos) + 1]
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    stopped = False
    if stop_strings:
        positions = [text.find(marker) for marker in stop_strings if marker in text]
        if positions:
            text = text[:min(positions)]
            ids = tokenizer.encode(text, add_special_tokens=False)
            ended = False
            stopped = True
    row = {
        "completion": text, "token_ids": ids, "generated_tokens": len(ids),
        "hit_limit": not stopped and len(ids) == limit, "ended_with_eos": ended,
        "truncated": not ended and not stopped and len(ids) >= limit,
        **score(text, gold),
    }
    if stop_strings:
        row["stopped_on_stop_string"] = stopped
    return row


def check_prompt_lengths(rows, tokenizer, limit):
    prompts = [prompt_for(row["question"]) for row in rows]
    tokens = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    over = [row["id"] for row, ids in zip(rows, tokens) if len(ids) > limit]
    if over:
        raise ValueError(f"{len(over)} prompts exceed {limit}; examples: {over[:5]}. Increase the configured length.")
    return tokens


@torch.inference_mode()
def generate(model, tokenizer, rows, config, count, sample, examples=None, stop_strings=None):
    prompts = [prompt_for(row["question"], examples) for row in rows for _ in range(count)]
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    options = {"temperature": config["temperature"], "top_p": config["top_p"], "top_k": config["top_k"]} if sample else {}
    settings = GenerationConfig(
        max_new_tokens=config["max_completion_length"], do_sample=sample, use_cache=True,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, **options,
    )
    extra = {"tokenizer": tokenizer, "stop_strings": list(stop_strings)} if stop_strings else {}
    tokens = model.generate(**encoded, generation_config=settings, **extra)
    completions = tokens[:, encoded.input_ids.shape[1]:].tolist()
    return [
        [record_completion(tokenizer, ids, gold_for(row), settings.max_new_tokens, stop_strings=stop_strings)
         for ids in completions[index * count:(index + 1) * count]]
        for index, row in enumerate(rows)
    ]


@contextmanager
def measure(summary, phase):
    elapsed = allocated = reserved = 0.0

    def start_segment():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        parallel.barrier()
        return perf_counter()

    def stop_segment():
        nonlocal elapsed, allocated, reserved
        torch.cuda.synchronize()
        elapsed += perf_counter() - start
        allocated = max(allocated, torch.cuda.max_memory_allocated() / 2**30)
        reserved = max(reserved, torch.cuda.max_memory_reserved() / 2**30)

    @contextmanager
    def pause():
        nonlocal start
        stop_segment()
        yield
        start = start_segment()

    start = start_segment()
    yield pause
    stop_segment()
    wall, allocated, reserved = parallel.reduce_values([elapsed, allocated, reserved], "MAX")
    summary[phase] = {
        "wall_seconds": wall, "gpu_hours": wall * parallel.world_size() / 3600,
        "gpu_count": parallel.world_size(),
        "peak_allocated_gib": allocated, "peak_reserved_gib": reserved,
    }
