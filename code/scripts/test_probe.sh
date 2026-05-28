#!/usr/bin/env bash
set -euo pipefail

MODEL=${MODEL:-Qwen2.5-Coder-7B}
REPR_DIR=${REPR_DIR:-"$(dirname "$0")/../representations/$MODEL"}
PROBE_DIR=${PROBE_DIR:-"$(dirname "$0")/../probes/$MODEL"}
SAVE_PATH=${SAVE_PATH:-"$(dirname "$0")/../probes/$MODEL/test_metrics.json"}

cd "$(dirname "$0")/../src"
python -u test_probe.py \
    --repr_dir "$REPR_DIR" \
    --probe_dir "$PROBE_DIR" \
    --split val \
    --save_path "$SAVE_PATH"
