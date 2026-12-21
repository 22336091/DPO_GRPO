import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

VERIFIER_VERSION = 1
NUMBER = re.compile(r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)")
CALCULATOR = re.compile(r"<<[^>]*>>")


def prompt_for(question, examples=None):
    header = (
        "Solve the following math problem. Show your work.\n"
        "End with one line in the form #### <number>.\n\n"
    )
    if not examples:
        return f"{header}Question: {question}\nSolution:\n"
    shots = "\n\n".join(
        f"Question: {item['question']}\nSolution:\n{item['completion']}"
        for item in examples
    )
    return f"{header}{shots}\n\nQuestion: {question}\nSolution:\n"


def decimal_number(text):
    if not NUMBER.fullmatch(text):
        return None
    return Decimal(text.replace(",", ""))


def parse_answer(text):
    lines = text.rstrip().splitlines()
    markers = [i for i, line in enumerate(lines) if line.lstrip().startswith("####")]
    if len(markers) != 1:
        return None, "multiple_answer_lines" if markers else "missing_answer_line"
    if markers[0] != len(lines) - 1:
        return None, "answer_not_last"
    value = decimal_number(lines[-1].lstrip()[4:].strip())
    return value, None if value is not None else "invalid_number"


def score(completion, gold):
    value, error = parse_answer(completion)
    expected = decimal_number(gold) if gold is not None else None
    correct = value is not None and expected is not None and value == expected
    return {
        "parsed": format(value, "f") if value is not None else None,
        "format_valid": error is None,
        "error": error,
        "gold_invalid": expected is None,
        "answer_match": correct,
        "reward": int(correct),
    }


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_rows(path, rows):
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            write_row(stream, row)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_hash(path):
    path = Path(path)
    files = sorted(p for p in path.iterdir() if p.is_file())
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError(f"No safetensors weights in {path}")
    inventory = "\n".join(f"{p.name} {file_hash(p)}" for p in files)
    return hashlib.sha256(inventory.encode()).hexdigest()
