#!/usr/bin/env bash
unset LD_LIBRARY_PATH
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-3B}
TAG=${TAG:-$(basename "$MODEL")}
ROOT=/home/wyu3/workspace/moc/code
cd "$ROOT/src"
echo "== train probes (layer -1) =="
python -u train_probe.py \
  --repr_dir  "$ROOT/representations/$TAG" \
  --save_path "$ROOT/probes/$TAG" \
  --kind linear --layers -1 \
  --val_size 0.2 --epochs 150 --lr 1e-3 --wd 1e-4 --optimizer adam
echo "== test probes on val =="
python -u test_probe.py \
  --repr_dir  "$ROOT/representations/$TAG" \
  --probe_dir "$ROOT/probes/$TAG" \
  --split val \
  --save_path "$ROOT/probes/$TAG/test_metrics.json"
