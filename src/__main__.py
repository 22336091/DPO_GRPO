import argparse
import os
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .common import VERIFIER_VERSION, dump_json, file_hash, read_json, read_rows, score
from . import parallel


def parser():
    cli = argparse.ArgumentParser(description="GSM8K SFT, offline DPO and online GRPO")
    cli.add_argument("--config", type=Path, default=Path("configs/main.json"))
    cli.add_argument("--gpus", type=parallel.gpu_list, help="GPU indices, e.g. 0,1,2,3")
    commands = cli.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare")
    prepare.add_argument("--data", type=Path, default=Path("data/gsm8k"))
    prepare.add_argument("--model-revision", default="main")
    prepare.add_argument("--dataset-revision", default="main")
    commands.add_parser("check-verifier")

    for name in ("sft", "pairs", "dpo", "grpo", "evaluate", "aggregate", "audit-export", "audit-score"):
        command = commands.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name in parallel.GPU_STAGES:
            command.add_argument("--gpus", type=parallel.gpu_list, default=argparse.SUPPRESS,
                                 help="Comma-separated GPU indices, default: first visible GPU")
            command.add_argument("--data", type=Path, default=Path("data/gsm8k"))
        if name in {"pairs", "dpo", "grpo"}:
            command.add_argument("--sft", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--sft", type=Path, help="Model directory (defaults to manifest base model for --method base)")
        if name in {"pairs", "dpo", "grpo", "sft"}:
            command.add_argument("--limit", type=int, help="Use a fixed prefix of the applicable training split")
        if name in {"dpo", "grpo", "sft"}:
            command.add_argument("--epochs", type=int, default=1)
        if name == "pairs":
            command.add_argument("--rounds", type=int, default=1, help="Independent groups per alignment question")
        if name in {"dpo", "grpo"}:
            command.add_argument("--validate-thirds", action="store_true", help="Validate at 1/3 and 2/3 of optimizer steps")
        if name == "evaluate":
            command.add_argument("--split", choices=["validation", "test"], default="validation")
            command.add_argument("--method", choices=["base", "sft", "dpo", "grpo"], required=True)
            command.add_argument("--adapter", type=Path)
            command.add_argument("--few-shot", type=Path, help="Optional JSONL of few-shot demonstrations")
            command.add_argument("--allow-test", action="store_true", help="Enable test after freezing the experiment")
        if name in {"dpo", "aggregate"}:
            command.add_argument("--pairs", type=Path, required=True, help="Offline sampling run directory")
        if name in {"aggregate", "audit-export"}:
            for method in ("sft", "dpo", "grpo"):
                command.add_argument(f"--{method}-eval", type=Path, required=True)
                if name == "aggregate":
                    command.add_argument(f"--{method}-run", type=Path, required=True)
        if name == "audit-export":
            command.add_argument("--per-method", type=int, default=60)
        if name == "audit-score":
            command.add_argument("--key", type=Path, required=True)
            command.add_argument("--annotations", type=Path, required=True)
    return cli


def verifier_examples():
    cases = [
        ("Work\n#### 1,200.00", "1200", True, 1),
        ("#### -5.20", "-5.2", True, 1),
        ("#### 0", "-0", True, 1),
        ("#### 3", "4", True, 0),
        ("#### 12,00", "1200", False, 0),
        ("#### 1200 dollars", "1200", False, 0),
        ("#### 1200\n#### 1200", "1200", False, 0),
        ("#### 1200\nStill working", "1200", False, 0),
        ("The product is 1200.", "1200", False, 0),
        ("Question: ...\nSolution:\n####", "1200", False, 0),
        ("#### 3/4", "0.75", False, 0),
        ("#### 1e3", "1000", False, 0),
        ("#### NaN", "0", False, 0),
    ]
    for text, gold, valid, reward in cases:
        result = score(text, gold)
        if (result["format_valid"], result["reward"]) != (valid, reward):
            raise AssertionError((text, result))
    print(f"{len(cases)} verifier cases passed")


def run(args, config):
    command = args.command
    if command == "prepare":
        from .prepare import prepare

        prepare(args, config)
        return
    if command == "check-verifier":
        verifier_examples()
        return

    if command == "evaluate":
        if args.method in {"base", "sft"} and args.adapter is not None:
            raise ValueError("Do not provide --adapter for base or SFT evaluation")
        if args.method in {"dpo", "grpo"} and args.adapter is None:
            raise ValueError("Provide --adapter for DPO and GRPO")
        if args.method != "base" and args.sft is None:
            raise ValueError("Provide --sft for SFT, DPO and GRPO evaluation")
        if args.split == "test" and not args.allow_test:
            raise ValueError("Official test requires --allow-test after the experiment is frozen")
    if getattr(args, "rounds", 1) < 1:
        raise ValueError("--rounds must be positive")
    if getattr(args, "epochs", 1) < 1:
        raise ValueError("--epochs must be a positive integer")
    if command == "audit-export" and args.per_method < 1:
        raise ValueError("--per-method must be positive")

    if command in parallel.GPU_STAGES:
        parallel.setup(args.gpus)
    try:
        run_recorded(args, config)
    finally:
        if command in parallel.GPU_STAGES:
            parallel.finish()


def run_recorded(args, config):
    output_root = Path("outputs").resolve()
    out = args.out.resolve()
    args.logs = (Path("logs") / out.relative_to(output_root)
                 if out.is_relative_to(output_root) else out / "logs")
    if parallel.rank() == 0:
        manifest_hash = file_hash(args.data / "manifest.json") if hasattr(args, "data") else None
        if args.logs.exists():
            raise FileExistsError(f"Choose a new run name to preserve {args.logs}")
        args.out.mkdir(parents=True, exist_ok=False)
        args.logs.mkdir(parents=True, exist_ok=False)
        sources = Path(__file__).parent.glob("*.py")
        dump_json(args.out / "run.json", {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "config": config, "verifier_version": VERIFIER_VERSION,
            "world_size": parallel.world_size(), "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            "source_sha256": {path.name: file_hash(path) for path in sorted(sources)},
            "data_manifest_sha256": manifest_hash,
        })
    parallel.barrier()
    try:
        run_stage(args, config)
        parallel.barrier()
        if parallel.rank() == 0:
            metrics = args.out / "metrics.json"
            dump_json(args.logs / "summary.json", {
                "finished_utc": datetime.now(timezone.utc).isoformat(), "output": str(args.out),
                "world_size": parallel.world_size(),
                "phases": read_json(metrics)["phases"] if metrics.exists() else {},
            })
    except BaseException as error:
        failure = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        dump_json(args.logs / f"failure-{parallel.rank()}.json", failure)
        if parallel.rank() == 0:
            dump_json(args.out / "failure.json", failure)
        raise


def run_stage(args, config):
    command = args.command
    if command in {"aggregate", "audit-export", "audit-score"}:
        from .report import aggregate, audit_export, audit_score

        {"aggregate": aggregate, "audit-export": audit_export, "audit-score": audit_score}[command](args, config)
        return

    split = args.split if command == "evaluate" else "sft" if command == "sft" else "alignment"
    manifest = read_json(args.data / "manifest.json")
    file = args.data / f"{split}.jsonl"
    if file_hash(file) != manifest["split_files"][split]:
        raise ValueError(f"Split has changed since preparation: {file}")
    rows = read_rows(file)
    if len(rows) != manifest["counts"][split] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected count or duplicate IDs in {file}")
    limit = getattr(args, "limit", None)
    if limit is not None:
        if not 1 <= limit <= len(rows):
            raise ValueError(f"--limit must be in [1, {len(rows)}]")
        rows = rows[:limit]
    if command in {"pairs", "evaluate"}:
        from .generate import evaluate, sample_pairs

        (sample_pairs if command == "pairs" else evaluate)(args, config, rows)
        return

    from .train import train

    args.model = Path(manifest["model_dir"])
    probe = read_rows(args.data / "validation.jsonl")[0]
    pairs = None
    if command == "dpo":
        sampling = read_json(args.pairs / "metrics.json")
        if sampling["question_ids"] != [row["id"] for row in rows]:
            raise ValueError("Use the same --limit as the offline sampling run")
        sampling_config = read_json(args.pairs / "run.json")["config"]
        keys = ("num_generations", "temperature", "top_p", "top_k", "max_completion_length")
        if any(sampling_config[key] != config[key] for key in keys):
            raise ValueError("DPO and pair sampling use different rollout settings")
        pairs = read_rows(args.pairs / "pairs.jsonl")
        rounds = sampling.get("sampling_rounds", 1)
        if any(not 1 <= pair.get("round", 1) <= rounds for pair in pairs):
            raise ValueError("Pair outside saved sampling rounds")
        if len(pairs) != sampling["pair_count"]:
            raise ValueError("The saved pair count does not match sampling metrics")

    train(args, config, rows, probe, pairs)


if __name__ == "__main__":
    arguments = parser().parse_args()
    run(arguments, read_json(arguments.config))
