#!/usr/bin/env bash
# Extract per-block last-token hidden states for every CWE in SVEN, both splits.
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-Coder-7B}
DATA_ROOT=${DATA_ROOT:-"$(dirname "$0")/../data/sven"}
SAVE_PATH=${SAVE_PATH:-"$(dirname "$0")/../representations/$(basename "$MODEL")"}
FEW_SHOT=${FEW_SHOT:-2}
MAX_LEN=${MAX_LEN:-4096}

cd "$(dirname "$0")/../src"
python -u get_representation.py \
    --model_name "$MODEL" \
    --data_root "$DATA_ROOT" \
    --save_path "$SAVE_PATH" \
    --few_shot_pairs "$FEW_SHOT" \
    --max_len "$MAX_LEN" \
    --splits train val
