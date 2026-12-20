"""Offline GPU integration check with a random miniature Qwen2 and synthetic rows."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from src.common import dump_json, file_hash, prompt_for, read_json, read_rows, write_rows


def fixture(root):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed

    set_seed(42)

    base = root / "tiny"
    vocab = {s: i for i, s in enumerate("<pad> <eos> <unk> #### 1 2 3 + 4".split())}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>",
                                 eos_token="<eos>", unk_token="<unk>",
                                 model_input_names=["input_ids", "attention_mask"])
    tok.save_pretrained(base)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
        pad_token_id=0, eos_token_id=1, bos_token_id=1,
    ))
    model.save_pretrained(base)
    config = read_json("configs/main.json")
    config["max_completion_length"] = 6
    dump_json(root / "config.json", config)
    manifest = {"counts": {}, "split_files": {}, "model_dir": str(base)}
    # Four GPUs see eight questions each in the first rollout and one in the tail.
    for split, count in (("sft", 32), ("validation", 5), ("alignment", 68)):
        rows = [dict(id=f"{split}-{i}", question="1 + 1", gold="2", completion="#### 2") for i in range(count)]
        path = root / f"{split}.jsonl"
        write_rows(path, rows)
        manifest["split_files"][split] = file_hash(path)
        manifest["counts"][split] = count
    dump_json(root / "manifest.json", manifest)
    return rows


def check(root, gpus):
    rows = fixture(root)
    model = root / "sft/model"

    def stage(method, name, *options):
        print("Checking", name, flush=True)
        subprocess.run([sys.executable, "-m", "src", "--config", root / "config.json", method,
                        "--gpus", gpus, "--data", root, "--out", root / name, *options], check=True)
        metrics = read_json(root / name / "metrics.json")
        for phase in metrics["phases"].values():
            assert phase["gpu_count"] == len(gpus.split(","))
        return metrics

    sft = stage("sft", "sft")
    assert sft["optimizer_steps"] >= 2
    if len(gpus.split(",")) in (1, 2, 4):
        assert sft["global_batch_size"] == 16 and sft["policy_training_tokens"] == 800
    logs = read_rows(root / "sft/logs/train.jsonl")
    assert sum("loss" in line for line in logs) == sft["optimizer_steps"]
    sampled = stage("pairs", "sampled", "--sft", model, "--rounds", "6")
    candidates = read_rows(root / "sampled/candidates.jsonl")
    assert len(candidates) == len({r["candidate_id"] for r in candidates}) == len(rows) * 6 * 4
    assert sampled["group_count"] == len(rows) * 6
    # A random model may have zero correct answers. Test DPO with a separate, known pair fixture.
    pairs = root / "fixture"
    pairs.mkdir()
    dump_json(pairs / "run.json", read_json(root / "sampled/run.json"))
    write_rows(pairs / "pairs.jsonl", [
        dict(id=r["id"], round=number, prompt=prompt_for(r["question"]), checkpoint_sha=sft["checkpoint_sha"],
             chosen="#### 2", rejected="#### 3", chosen_ids=[3, 5, 1], rejected_ids=[3, 6, 1])
        for number in range(1, 7) for r in rows[:16]
    ])
    dump_json(pairs / "metrics.json", {**sampled, "pair_count": 96})
    dpo = stage("dpo", "dpo", "--sft", model, "--pairs", pairs, "--validate-thirds")
    assert len(dpo["validation_steps"]) == 2
    for step in dpo["validation_steps"]:
        path = root / "dpo" / f"validation-step-{step}"
        assert len(read_rows(path / "predictions.jsonl")) == 25
        assert read_json(path / "metrics.json")["phases"]["evaluation"]["wall_seconds"] > 0
    assert list(dpo["phases"]) == ["optimization"]
    grpo = stage("grpo", "grpo", "--sft", model, "--validate-thirds")
    assert grpo["group_count"] == len(rows)
    groups = read_rows(root / "grpo/groups.jsonl")
    assert [g["id"] for g in groups] == [r["id"] for r in rows]
    assert all(len(g["completions"]) == 4 for g in groups)
    if len(gpus.split(",")) == 4:
        assert grpo["global_batch_size"] == 128 and grpo["optimizer_steps"] == 3
        assert grpo["generation_batch_size"] == 128 and grpo["rollout_count"] == 3
        assert grpo["validation_steps"] == [1, 2]
        assert [g["step"] for g in groups] == [0] * 32 + [1] * 32 + [2] * 4
        assert [g["rollout_step"] for g in groups] == [0] * 32 + [1] * 32 + [2] * 4
    workers = len(gpus.split(","))
    if workers in (1, 2, 4):
        decoupled_cfg = read_json(root / "config.json")
        decoupled_cfg["grpo_generation_questions_per_batch"] = 128 // (workers * decoupled_cfg["num_generations"])
        decoupled_cfg["grpo"]["target_global_batch_size"] = 16
        dump_json(root / "decoupled.json", decoupled_cfg)
        print("Checking grpo-decoupled", flush=True)
        subprocess.run([sys.executable, "-m", "src", "--config", root / "decoupled.json", "grpo",
                        "--gpus", gpus, "--data", root, "--sft", model, "--validate-thirds",
                        "--out", root / "grpo-decoupled"], check=True)
        decoupled = read_json(root / "grpo-decoupled/metrics.json")
        assert decoupled["group_count"] == len(rows)
        assert decoupled["generation_batch_size"] == 128 and decoupled["global_batch_size"] == 16
        assert decoupled["rollout_count"] == 3 and decoupled["optimizer_steps"] == 17
        assert decoupled["validation_steps"] == [6, 11]
        dgroups = read_rows(root / "grpo-decoupled/groups.jsonl")
        assert [g["id"] for g in dgroups] == [r["id"] for r in rows]
        assert [g["step"] for g in dgroups] == [i // 4 for i in range(len(rows))]
        assert [g["rollout_step"] for g in dgroups] == [0] * 32 + [8] * 32 + [16] * 4
        dlogs = read_rows(root / "grpo-decoupled/logs/train.jsonl")
        assert sum("loss" in line for line in dlogs) == 17
    report_args = []
    for method in ("sft", "dpo", "grpo"):
        adapter = [] if method == "sft" else ["--adapter", root / method / "adapter"]
        stage("evaluate", f"eval-{method}", "--sft", model, "--method", method, *adapter)
        evaluation = root / f"eval-{method}"
        records = read_rows(evaluation / "predictions.jsonl")
        assert len(records) == len({(r["id"], r["mode"], r["sample_index"]) for r in records}) == 25
        report_args.extend([f"--{method}-run", root / method, f"--{method}-eval", evaluation])
    subprocess.run([sys.executable, "-m", "src", "--config", root / "config.json", "aggregate",
                    "--pairs", pairs, "--out", root / "report", *report_args], check=True)
    assert len((root / "report/results.csv").read_text().splitlines()) == 4
    assert len((root / "report/dpo_validation.csv").read_text().splitlines()) == 4
    assert len((root / "report/grpo_validation.csv").read_text().splitlines()) == 4
    print("GPU smoke test passed", gpus)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0")
    with TemporaryDirectory(prefix="nlp-check-") as folder:
        os.environ.update(HF_HOME=folder, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                          OMP_NUM_THREADS="1", MPLCONFIGDIR=folder)
        check(Path(folder), parser.parse_args().gpus)
