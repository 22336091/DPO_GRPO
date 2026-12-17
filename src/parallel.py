"""Single-node launch and shared-file coordination. Keep CUDA imports after GPU selection."""
import argparse
import json
import os
import sys
from contextlib import ExitStack
from itertools import zip_longest


GPU_STAGES = {"sft", "dpo", "grpo", "pairs", "evaluate"}


def gpu_list(value):
    devices = [item.strip() for item in value.split(",")]
    if not all(item.isascii() and item.isdecimal() for item in devices):
        raise argparse.ArgumentTypeError("Use comma-separated GPU indices, e.g. --gpus 0,2")
    devices = [str(int(item)) for item in devices]
    if len(devices) != len(set(devices)):
        raise argparse.ArgumentTypeError("GPU indices must be unique")
    return ",".join(devices)


def rank():
    return int(os.environ.get("RANK", 0))


def world_size():
    return int(os.environ.get("WORLD_SIZE", 1))


def setup(gpus):
    if "LOCAL_RANK" not in os.environ:
        # Default to a single device, respecting a pre-existing visibility mask.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        selected = gpus if gpus is not None else visible.split(",")[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = selected
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        workers = len(selected.split(","))
        if workers > 1:
            os.execv(sys.executable, [
                sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nproc-per-node", str(workers), "--module", "src", *sys.argv[1:],
            ])

    import torch
    import torch.distributed as dist

    local = int(os.environ.get("LOCAL_RANK", 0))
    if gpus is not None and gpus != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Use python -m src with --gpus, without an external torchrun launcher")
    if torch.cuda.device_count() != world_size() or local != rank():
        raise RuntimeError("Expected one visible CUDA device per local worker. Check --gpus and nvidia-smi.")
    torch.cuda.set_device(local)
    if world_size() > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))


def barrier():
    if world_size() > 1:
        import torch.distributed as dist
        dist.barrier()


def finish():
    if world_size() > 1:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()


def reduce_values(values, operation):
    if world_size() == 1:
        return values
    import torch
    import torch.distributed as dist
    tensor = torch.tensor(values, dtype=torch.float64, device="cuda")
    dist.all_reduce(tensor, op=getattr(dist.ReduceOp, operation))
    return tensor.tolist()


def shard(out, name, index=None):
    return out / f".{name}.{rank() if index is None else index}.jsonl"


def interleave(out, name, expected_ids):
    """Merge round-robin question shards, checking missing/duplicate/tail records."""
    files = [shard(out, name, i) for i in range(world_size())]
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open(encoding="utf-8")) for path in files]
        lines = (line for batch in zip_longest(*streams) for line in batch if line is not None)
        for expected, line in zip(expected_ids, lines, strict=True):
            row = json.loads(line)
            if row["id"] != expected:
                raise ValueError(f"Unexpected {name} question: {row['id']}, expected {expected}")
            yield row
    for path in files:
        path.unlink()
