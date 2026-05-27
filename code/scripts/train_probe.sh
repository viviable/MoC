#!/usr/bin/env bash
# Train one probe per CWE; search the last 8 transformer blocks by default.
set -euo pipefail

MODEL=${MODEL:-Qwen2.5-Coder-7B}
REPR_DIR=${REPR_DIR:-"$(dirname "$0")/../representations/$MODEL"}
SAVE_PATH=${SAVE_PATH:-"$(dirname "$0")/../probes/$MODEL"}
KIND=${KIND:-linear}                 # linear | linear_pca | mlp
LAYERS=${LAYERS:-"-8 -7 -6 -5 -4 -3 -2 -1"}

cd "$(dirname "$0")/../src"
python -u train_probe.py \
    --repr_dir "$REPR_DIR" \
    --save_path "$SAVE_PATH" \
    --kind "$KIND" \
    --layers $LAYERS \
    --epochs 100 \
    --lr 5e-4 \
    --wd 1e-3 \
    --optimizer sgd
