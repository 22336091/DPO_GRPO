import math
from collections import Counter, deque
from functools import cache
from inspect import getsource
from time import perf_counter

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import TrainerCallback, set_seed
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
from trl.trainer.grpo_trainer import split_tensor_dict

from . import parallel
from .common import checkpoint_hash, dump_json, file_hash, prompt_for, read_json, read_rows, score, write_row
from .runtime import check_prompt_lengths, measure, model_at, precision, record_completion, tokenizer_at


class TrainingLog(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero:
            return
        with self.path.open("a", encoding="utf-8") as stream:
            write_row(stream, {"step": state.global_step, **(logs or {})})

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
        if finite and not torch.stack(finite).all().item():
            raise FloatingPointError(f"Nonfinite gradient at optimizer step {state.global_step + 1}")


class TokenCounter:
    def __init__(self, *args, **kwargs):
        self.training_tokens = 0
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, *args, **kwargs):
        if model.training:
            if "attention_mask" in inputs:
                masks = (inputs["attention_mask"],)
            elif "chosen_attention_mask" in inputs:
                masks = (inputs["prompt_attention_mask"], inputs["prompt_attention_mask"],
                         inputs["chosen_attention_mask"], inputs["rejected_attention_mask"])
            else:
                masks = (inputs["prompt_mask"], inputs["completion_mask"])
            self.training_tokens += sum(int(mask.sum().item()) for mask in masks)
        loss = super().compute_loss(model, inputs, *args, **kwargs)
        scalar = loss[0] if isinstance(loss, tuple) else loss
        if not torch.isfinite(scalar).all().item():
            raise FloatingPointError(f"Nonfinite loss at step {self.state.global_step}")
        return loss


class CountedSFT(TokenCounter, SFTTrainer):
    pass


class AlignmentValidation(TrainerCallback):
    """Evaluate the live adapter without advancing training RNG or its cost timer."""

    def __init__(self, args, config, parent_sha):
        self.method = args.command
        self.out = args.out
        self.config = config
        self.parent_sha = parent_sha
        self.tokenizer = tokenizer_at(args.sft)
        path = args.data / "validation.jsonl"
        manifest = read_json(args.data / "manifest.json")
        if file_hash(path) != manifest["split_files"]["validation"]:
            raise ValueError("Validation data has changed since preparation")
        self.rows = read_rows(path)

    def on_train_begin(self, args, state, control, **kwargs):
        if state.max_steps < 3:
            raise ValueError("--validate-thirds requires at least 3 optimizer steps")
        self.steps = {round(state.max_steps * part / 3) for part in (1, 2)}

    def on_step_end(self, args, state, control, model, **kwargs):
        if state.global_step not in self.steps:
            return
        from .generate import predict
        from .report import predictions, prediction_metrics

        step = state.global_step
        out = self.out / f"validation-step-{step}"
        meta = {"method": self.method, "split": "validation", "step": step, "max_steps": state.max_steps,
                "parent_sha": self.parent_sha, "sft_sha": self.parent_sha, "phases": {}}
        devices = [model.device.index] if model.device.type == "cuda" else []
        with self.pause(), torch.random.fork_rng(devices=devices):
            if state.is_world_process_zero:
                print(f"{self.method.upper()} validation at step {step}/{state.max_steps}", flush=True)
                out.mkdir()
                model.save_pretrained(out / "adapter")
                meta["adapter_sha"] = meta["checkpoint_sha"] = checkpoint_hash(out / "adapter")
            parallel.barrier()
            model.eval()
            try:
                with measure(meta["phases"], "evaluation"):
                    predict(out, model, self.tokenizer, self.rows, self.config)
            finally:
                model.train()
            if state.is_world_process_zero:
                groups = predictions(out)
                ids = sorted(row["id"] for row in self.rows)
                scores, _, _ = prediction_metrics(groups, ids, self.config["num_generations"])
                meta.update(scores)
                dump_json(out / "metrics.json", meta)
                print(scores, flush=True)


class SampledDPO(TokenCounter, DPOTrainer):
    @staticmethod
    def tokenize_row(features, processing_class, max_prompt_length, max_completion_length, add_special_tokens):
        # Reuse the sampled tokens, including EOS only if it was generated.
        return {
            "prompt_input_ids": processing_class(features["prompt"], add_special_tokens=False)["input_ids"],
            "chosen_input_ids": features["chosen_ids"],
            "rejected_input_ids": features["rejected_ids"],
        }


def online_reward(completions, gold, **kwargs):
    return [score(text, expected)["reward"] for text, expected in zip(completions, gold, strict=True)]


@cache
def batched_grpo_rollout():
    # TRL 0.19.1 has no hook for extracting the valid token IDs from a rollout.
    upstream = GRPOTrainer._generate_and_score_completions
    source = getsource(upstream)
    old = """        completion_ids_list = [
            [id.item() for id, m in zip(row, mask_row) if m] for row, mask_row in zip(completion_ids, completion_mask)
        ]"""
    new = """        completion_ids_list = [
            [token for token, keep in zip(ids, mask) if keep]
            for ids, mask in zip(completion_ids.tolist(), completion_mask.tolist())
        ]"""
    if source.count(old) != 1:
        raise RuntimeError("GRPO token batching expects the rollout implementation from TRL 0.19.1")

    # Bind the patched method to TRL's class and globals so its zero-argument super() still resolves correctly.
    namespace = {}
    binding = (
        "def bind_rollout(__class__):\n"
        + source.replace(old, new)
        + "    return _generate_and_score_completions\n"
    )
    exec(compile(binding, "<TRL GRPO rollout with batched token reads>", "exec"), upstream.__globals__, namespace)
    return namespace["bind_rollout"](GRPOTrainer)


class LoggedGRPO(TokenCounter, GRPOTrainer):
    def __init__(self, *args, output_dir, **kwargs):
        self.run_path = output_dir
        self.rollout_seconds = 0.0
        self.rollout_count = 0
        self.pending_batches = deque()
        self.accumulation_scale = 1.0
        super().__init__(*args, **kwargs)

    def get_train_dataloader(self):
        # TRL 0.19.1 drops incomplete generation batches. Shard by question here
        # (the same order as parallel.interleave), without a second Accelerate shard.
        workers = self.accelerator.num_processes
        local = range(self.accelerator.process_index, len(self.train_dataset), workers)
        questions = self.args.generation_batch_size // (workers * self.num_generations)
        micro = self.args.per_device_train_batch_size
        per_update = micro * self.args.gradient_accumulation_steps // self.num_generations
        if questions > per_update and questions % per_update:
            raise ValueError("Decoupled GRPO requires generation_batch_size to be a multiple of global_batch_size")
        batches = []
        start = 0
        while start < len(local):
            if questions > per_update:
                # Decoupled rollout: one generation batch feeds multiple optimizer updates.
                stop = min(len(local), start + questions)
            else:
                # Coupled rollout: never carry generated answers across an optimizer update.
                stop = start + min(questions, per_update - start % per_update)
            indices = [i for i in local[start:stop] for _ in range(self.num_generations)]
            # One loader step per training microbatch, including the short final rollout.
            batches.extend([indices] * (len(indices) // micro))
            start = stop
        return DataLoader(self.train_dataset, batch_sampler=batches, collate_fn=self.data_collator)

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, items = super().get_batch_samples(epoch_iterator, num_batches, device)
        # Transformers 4.53.3 divides every loss by the configured accumulation
        # count, even for the last update. All local microbatches have equal size.
        if batches:
            self.accumulation_scale = self.args.gradient_accumulation_steps / len(batches)
        return batches, items

    def _compute_loss(self, model, inputs):
        loss = super()._compute_loss(model, inputs)
        return loss * self.accumulation_scale if model.training else loss

    def _prepare_inputs(self, generation_batch):
        if not self.model.training:
            return super()._prepare_inputs(generation_batch)
        if not self.pending_batches:
            rollout = self._generate_and_score_completions(generation_batch)
            # Keep each question's answers adjacent, consuming every answer once.
            chunks = len(generation_batch) // self.args.per_device_train_batch_size
            self.pending_batches.extend(split_tensor_dict(rollout, chunks))
        return self.pending_batches.popleft()

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
        # TRL otherwise computes reference logits for all local completions at once.
        return super()._get_per_token_logps(
            model, input_ids, attention_mask, logits_to_keep,
            batch_size=batch_size or self.args.per_device_train_batch_size,
        )

    def _generate_and_score_completions(self, inputs):
        started = perf_counter()
        self.rollout_count += 1
        rollout = batched_grpo_rollout()
        model = self.accelerator.unwrap_model(self.model)
        # Qwen suppresses the generation cache while checkpointing is active in train mode.
        checkpointing = model.is_gradient_checkpointing
        decoupled = self.args.steps_per_generation > self.args.gradient_accumulation_steps
        if checkpointing:
            model.gradient_checkpointing_disable()
        try:
            output = rollout(self, inputs)
            if decoupled and output.get("old_per_token_logps") is None:
                input_ids = torch.cat([output["prompt_ids"], output["completion_ids"]], dim=1)
                attention_mask = torch.cat([output["prompt_mask"], output["completion_mask"]], dim=1)
                logits_to_keep = output["completion_ids"].size(1)
                with torch.no_grad():
                    output["old_per_token_logps"] = self._get_per_token_logps(
                        model, input_ids, attention_mask, logits_to_keep
                    )
        finally:
            if checkpointing:
                model.gradient_checkpointing_enable(self.args.gradient_checkpointing_kwargs)
        if decoupled:
            old_logps = output.get("old_per_token_logps")
            if old_logps is None or old_logps.shape != output["completion_ids"].shape:
                raise ValueError("Decoupled GRPO requires old_per_token_logps matching completion_ids")
        tokenizer = self.processing_class
        masks = output["completion_mask"].tolist()
        tokens = output["completion_ids"].tolist()
        advantages = output["advantages"].tolist()
        size = self.num_generations
        per_update = self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps // size
        with parallel.shard(self.run_path, "groups").open("a", encoding="utf-8") as stream:
            for start in range(0, len(inputs), size):
                group = inputs[start:start + size]
                ids = {row["sample_id"] for row in group}
                if len(group) != size or len(ids) != 1:
                    raise ValueError("GRPO sampler did not return a complete same-question group")
                question_id = group[0]["sample_id"]
                gold = group[0]["gold"]
                completions = [
                    record_completion(tokenizer, [token for token, keep in zip(tokens[i], masks[i]) if keep],
                                      gold, self.max_completion_length)
                    for i in range(start, start + size)
                ]
                count = sum(row["reward"] for row in completions)
                actual = advantages[start:start + size]
                if count in (0, size):
                    expected = [0.0] * size
                else:
                    mean = count / size
                    std = math.sqrt(count * (size - count) / (size * (size - 1)))
                    expected = [(row["reward"] - mean) / (std + 1e-4) for row in completions]
                if any(abs(a - b) > 1e-5 for a, b in zip(actual, expected, strict=True)):
                    raise ValueError("GRPO advantages disagree with the shared verifier")
                update_step = self.state.global_step + (start // size) // per_update
                write_row(stream, {
                    "step": update_step, "rollout_step": self.state.global_step,
                    "id": question_id, "gold": gold,
                    "correct_count": count, "advantages": actual, "completions": completions,
                })
        self.rollout_seconds += perf_counter() - started
        return output


def group_stats(out, expected_ids):
    histogram = Counter()
    generated = truncated = 0
    with (out / "groups.jsonl").open("w", encoding="utf-8") as stream:
        for group in parallel.interleave(out, "groups", expected_ids):
            write_row(stream, group)
            histogram[group["correct_count"]] += 1
            for answer in group["completions"]:
                generated += answer["generated_tokens"]
                truncated += answer["truncated"]
    return dict(group_count=len(expected_ids), group_reward_histogram=histogram,
                generated_tokens=generated, truncated=truncated)


def grpo_num_generations(config):
    size = config["grpo"].get("num_generations", config["num_generations"])
    if type(size) is not int or size < 2:
        raise ValueError("grpo.num_generations must be an integer >= 2")
    return size


def batch_settings(config, method, questions):
    settings = config[method].copy()
    micro = settings["per_device_train_batch_size"]
    workers = parallel.world_size()
    group = settings.pop("num_generations", config["num_generations"]) if method == "grpo" else 1
    if micro < 1 or (method == "grpo" and (type(group) is not int or group < 2 or group % micro)):
        raise ValueError("Use a positive microbatch dividing the GRPO group size (at least 2)")
    if method == "grpo" and questions % workers:
        raise ValueError(f"GRPO needs a multiple of {workers} questions. Use matching --limit for pairs, dpo and grpo.")
    # Accumulate complete question groups, independent of the rollout size.
    unit = workers * (group if method == "grpo" else micro)
    default = config.get("target_global_batch_size", micro * settings.get("gradient_accumulation_steps", 1))
    target = settings.pop("target_global_batch_size", default)
    if type(target) is not int or target < 1:
        raise ValueError(f"{method}.target_global_batch_size must be a positive integer")
    batches = max(1, round(target / unit))
    settings["gradient_accumulation_steps"] = batches * unit // (workers * micro)
    return settings


def shared_args(args, config, dtype):
    return {
        "output_dir": str(args.out / "trainer"),
        "num_train_epochs": args.epochs,
        "seed": config["seed"], "data_seed": config["seed"],
        "optim": "adamw_torch", "adam_beta1": 0.9, "adam_beta2": 0.999, "adam_epsilon": 1e-8,
        "weight_decay": 0.0, "lr_scheduler_type": "cosine", "warmup_ratio": 0.0,
        "max_grad_norm": 1.0, "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": dtype == torch.bfloat16, "fp16": dtype == torch.float16,
        "save_strategy": "epoch", "logging_steps": 1, "logging_nan_inf_filter": False,
        "report_to": "none", "ddp_find_unused_parameters": False,
    }


def sft_data(rows, tokenizer, config):
    prompts = check_prompt_lengths(rows, tokenizer, config["max_prompt_length"])
    result = []
    for row, prompt in zip(rows, prompts, strict=True):
        completion = tokenizer.encode(row["completion"], add_special_tokens=False)
        eos = tokenizer.eos_token_id
        if eos in completion:
            raise ValueError(f"Embedded EOS in demonstration {row['id']}")
        completion.append(eos)
        ids = prompt + completion
        if len(ids) > config["max_sequence_length"]:
            raise ValueError(f"{row['id']} has {len(ids)} tokens. Raise max_sequence_length before training.")
        result.append({"input_ids": ids, "labels": [-100] * len(prompt) + completion})
    return Dataset.from_list(result)


def sft_collator(pad_id):
    def collate(rows):
        length = max(len(row["input_ids"]) for row in rows)
        padding = [length - len(row["input_ids"]) for row in rows]
        return {
            "input_ids": torch.tensor([row["input_ids"] + [pad_id] * n for row, n in zip(rows, padding)]),
            "attention_mask": torch.tensor([[1] * len(row["input_ids"]) + [0] * n for row, n in zip(rows, padding)]),
            "labels": torch.tensor([row["labels"] + [-100] * n for row, n in zip(rows, padding)]),
        }
    return collate


@torch.inference_mode()
def probe_logits(model, tokenizer, question):
    tokens = tokenizer(prompt_for(question), return_tensors="pt", add_special_tokens=False).to(model.device)
    if len(tokens.input_ids[0]) == 0:
        raise ValueError("Empty probe")
    return model(**tokens, use_cache=False).logits[0, -1].float().cpu()


def train(args, config, rows, probe, pairs=None):
    settings = batch_settings(config, args.command, len(rows))
    dtype = precision()
    set_seed(config["seed"])
    method = args.command
    parent = args.model if method == "sft" else args.sft
    tokenizer = tokenizer_at(parent)
    model = model_at(parent, tokenizer, dtype)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **config["lora"]))
    options = shared_args(args, config, dtype)
    callbacks = [TrainingLog(args.logs / "train.jsonl")]
    stats = {
        "method": method, "seed": config["seed"], "question_count": len(rows),
        "phases": {}, "question_ids": [row["id"] for row in rows],
        "parent_sha": None if method == "sft" else checkpoint_hash(parent),
        "trainable_parameters": model.get_nb_trainable_parameters()[0],
        "precision": str(dtype), "world_size": parallel.world_size(),
        "global_batch_size": (settings["per_device_train_batch_size"] *
                              settings["gradient_accumulation_steps"] * parallel.world_size()),
    }
    validation = None
    if getattr(args, "validate_thirds", False):
        validation = AlignmentValidation(args, config, stats["parent_sha"])
        callbacks.append(validation)
    if method == "sft":
        trainer = CountedSFT(
            model=model, processing_class=tokenizer, callbacks=callbacks,
            args=SFTConfig(**options, **settings, max_length=config["max_sequence_length"],
                           dataset_kwargs={"skip_prepare_dataset": True}),
            train_dataset=sft_data(rows, tokenizer, config), data_collator=sft_collator(tokenizer.pad_token_id),
        )
    elif method == "dpo":
        by_id = {row["id"]: row for row in rows}
        if not pairs or len({(pair["id"], pair.get("round", 1)) for pair in pairs}) != len(pairs):
            raise ValueError("Expected nonempty pairs with unique (question, round) keys")
        for pair in pairs:
            row = by_id[pair["id"]]
            if pair["checkpoint_sha"] != stats["parent_sha"] or pair["prompt"] != prompt_for(row["question"]):
                raise ValueError(f"Pair provenance mismatch for {pair['id']}")
            length = len(tokenizer.encode(pair["prompt"], add_special_tokens=False))
            for field, label in (("chosen", 1), ("rejected", 0)):
                ids = pair[f"{field}_ids"]
                if length > config["max_prompt_length"] or length + len(ids) > config["max_sequence_length"]:
                    raise ValueError(f"Pair exceeds token limits for {pair['id']}")
                decoded = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if decoded != pair[field] or score(decoded, row["gold"])["reward"] != label:
                    raise ValueError(f"Pair scores changed for {pair['id']}")
        trainer = SampledDPO(
            model=model, processing_class=tokenizer, callbacks=callbacks, ref_model=None,
            args=DPOConfig(**options, **settings, loss_type="sigmoid",
                           max_prompt_length=config["max_prompt_length"], max_length=config["max_sequence_length"]),
            train_dataset=Dataset.from_list([
                {key: pair[key] for key in ("prompt", "chosen", "rejected", "chosen_ids", "rejected_ids")}
                for pair in pairs
            ]),
        )
        stats["pair_count"] = len(pairs)
    else:
        check_prompt_lengths(rows, tokenizer, config["max_prompt_length"])
        size = grpo_num_generations(config)
        questions_per_batch = config.get("grpo_generation_questions_per_batch", 1)
        if type(questions_per_batch) is not int or questions_per_batch < 1:
            raise ValueError("grpo_generation_questions_per_batch must be a positive integer")
        generation_batch = questions_per_batch * size * parallel.world_size()
        trainer = LoggedGRPO(
            model=model, processing_class=tokenizer, callbacks=callbacks, output_dir=args.out,
            reward_funcs=online_reward,
            args=GRPOConfig(
                **options, **settings, use_vllm=False, shuffle_dataset=False,
                num_generations=size, num_iterations=1, generation_batch_size=generation_batch,
                max_prompt_length=config["max_prompt_length"], max_completion_length=config["max_completion_length"],
                temperature=config["temperature"], top_p=config["top_p"], top_k=config["top_k"],
                scale_rewards=True, loss_type="grpo", mask_truncated_completions=False,
            ),
            train_dataset=Dataset.from_list([
                {"sample_id": row["id"], "prompt": prompt_for(row["question"]), "gold": row["gold"]} for row in rows
            ]),
        )
        trainer.generation_config.use_cache = True
        trainer.generation_config.eos_token_id = tokenizer.eos_token_id
        trainer.generation_config.pad_token_id = tokenizer.pad_token_id

    if parallel.rank() == 0:
        dump_json(args.out / "trainer_args.json", trainer.args.to_dict())
    if method != "sft":
        if trainer.ref_model is not None:
            raise ValueError("Expected TRL to use the adapter-disabled SFT as its reference")
        trainer.model.eval()
        active = probe_logits(trainer.model, tokenizer, probe["question"])
        with trainer.model.disable_adapter():
            reference = probe_logits(trainer.model, tokenizer, probe["question"])
        stats["initial_adapter_reference_max_logit_delta"] = (active - reference).abs().max().item()
        torch.testing.assert_close(active, reference, atol=1e-5, rtol=1e-5)
    with measure(stats["phases"], "optimization" if method != "grpo" else "online_generation_and_training") as pause:
        if validation:
            validation.pause = pause
        trainer.train()
    if validation:
        stats["validation_steps"] = sorted(validation.steps)
    stats["optimizer_steps"] = trainer.state.global_step
    first_log = next((row for row in trainer.state.log_history if "loss" in row), {})
    if method == "dpo":
        stats["first_logged_loss"] = first_log.get("loss")
    elif method == "grpo":
        stats["first_logged_kl"] = first_log.get("kl")
    stats["policy_training_tokens"] = int(parallel.reduce_values([trainer.training_tokens], "SUM")[0])
    if method == "grpo":
        stats["num_generations"] = size
        stats["generation_batch_size"] = generation_batch
        stats["rollout_count"] = int(parallel.reduce_values([trainer.rollout_count], "MAX")[0])
        stats["rollout_scoring_reference_wall_seconds"] = parallel.reduce_values(
            [trainer.rollout_seconds], "MAX"
        )[0]
    if parallel.rank() != 0:
        return
    if method == "grpo":
        stats.update(group_stats(args.out, stats["question_ids"] * args.epochs))
        stats["generated_answers"] = stats["group_count"] * size

    target = args.out / ("model" if method == "sft" else "adapter")
    if method == "sft":
        model.eval()
        before = probe_logits(model, tokenizer, probe["question"])
        merged = model.merge_and_unload(safe_merge=True)
        after = probe_logits(merged, tokenizer, probe["question"])
        stats["merge_probe"] = {
            "id": probe["id"], "max_next_token_logit_delta": (before - after).abs().max().item(),
            "same_greedy_next_token": before.argmax().item() == after.argmax().item(),
        }
        merged.save_pretrained(target, safe_serialization=True)
        tokenizer.save_pretrained(target)
    else:
        trainer.save_model(str(target))
    stats["checkpoint_sha"] = checkpoint_hash(target)
    dump_json(args.out / "metrics.json", stats)
