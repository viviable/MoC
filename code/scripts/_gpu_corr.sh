#!/usr/bin/env bash
unset LD_LIBRARY_PATH
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-3B}
TAG=${TAG:-$(basename "$MODEL")}
ROOT=/home/wyu3/workspace/moc/code
cd "$ROOT/src"
for m in ${METHODS:-g n t}; do
  echo "== correction method $m =="
  python -u corrections.py \
    --repr_dir  "$ROOT/representations/$TAG" \
    --probe_dir "$ROOT/probes/$TAG" \
    --save_path "$ROOT/corrections/$TAG" \
    --method "$m"
done
