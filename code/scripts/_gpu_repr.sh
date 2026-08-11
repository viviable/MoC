#!/usr/bin/env bash
# GPU wrapper for get_representation. Clears polluted LD_LIBRARY_PATH.
unset LD_LIBRARY_PATH
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-3B}
TAG=${TAG:-$(basename "$MODEL")}
ROOT=/home/wyu3/workspace/moc/code
CWES_ARG=${CWES_ARG:-}
python -u "$ROOT/src/get_representation.py" \
  --model_name "$MODEL" \
  --data_root "$ROOT/data/sven" \
  --save_path "$ROOT/representations/$TAG" \
  --few_shot_pairs 2 \
  --splits ${SPLITS:-train val} \
  $CWES_ARG
