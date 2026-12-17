#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
python -m src check-verifier
python -m src prepare "$@"
