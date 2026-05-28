#!/usr/bin/env bash
# Train one probe per CWE; by default search the whole transformer stack at
# LAYER_STRIDE. Set LAYERS="-4 -3 -2 -1" (or similar) to restrict the search.
set -euo pipefail

MODEL=${MODEL:-Qwen2.5-Coder-7B}
REPR_DIR=${REPR_DIR:-"$(dirname "$0")/../representations/$MODEL"}
SAVE_PATH=${SAVE_PATH:-"$(dirname "$0")/../probes/$MODEL"}
KIND=${KIND:-linear}                 # linear | linear_pca | mlp
LAYERS=${LAYERS:-""}
LAYER_STRIDE=${LAYER_STRIDE:-2}
VAL_SIZE=${VAL_SIZE:-0.2}

if [ -n "$LAYERS" ]; then
  LAYER_ARGS=(--layers $LAYERS)
else
  LAYER_ARGS=(--layer_stride "$LAYER_STRIDE")
fi

cd "$(dirname "$0")/../src"
python -u train_probe.py \
    --repr_dir "$REPR_DIR" \
    --save_path "$SAVE_PATH" \
    --kind "$KIND" \
    "${LAYER_ARGS[@]}" \
    --val_size "$VAL_SIZE" \
    --epochs 100 \
    --lr 5e-4 \
    --wd 1e-3 \
    --optimizer sgd
