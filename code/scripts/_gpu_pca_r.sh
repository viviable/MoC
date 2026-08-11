#!/usr/bin/env bash
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0
set -euo pipefail
TAG=${TAG:-Qwen2.5-Coder-3B}
ROOT=/home/wyu3/workspace/moc/code
cd "$ROOT/src"
echo "== train linear_pca probes (layer -1, pca_dim=64) =="
python -u train_probe.py \
  --repr_dir  "$ROOT/representations/$TAG" \
  --save_path "$ROOT/probes_pca/$TAG" \
  --kind linear_pca --pca_dim 40 --layers -1 \
  --val_size 0.2 --epochs 150 --lr 1e-3 --wd 1e-4 --optimizer adam
echo "== compute r correction from pca probes =="
python -u corrections.py \
  --repr_dir  "$ROOT/representations/$TAG" \
  --probe_dir "$ROOT/probes_pca/$TAG" \
  --save_path "$ROOT/corrections/$TAG" \
  --method r
