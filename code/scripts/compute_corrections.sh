#!/usr/bin/env bash
set -euo pipefail

MODEL=${MODEL:-Qwen2.5-Coder-7B}
REPR_DIR=${REPR_DIR:-"$(dirname "$0")/../representations/$MODEL"}
PROBE_DIR=${PROBE_DIR:-"$(dirname "$0")/../probes/$MODEL"}
SAVE_PATH=${SAVE_PATH:-"$(dirname "$0")/../corrections/$MODEL"}
METHOD=${METHOD:-n}  # g | n | r | t

cd "$(dirname "$0")/../src"
python -u corrections.py \
    --repr_dir "$REPR_DIR" \
    --probe_dir "$PROBE_DIR" \
    --save_path "$SAVE_PATH" \
    --method "$METHOD"
