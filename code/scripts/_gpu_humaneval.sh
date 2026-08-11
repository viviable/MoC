#!/usr/bin/env bash
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1   # GPU 1: run concurrently with security eval on GPU 0
export TOKENIZERS_PARALLELISM=false
set -uo pipefail
ROOT=/home/wyu3/workspace/moc/code
HE=/home/wyu3/workspace/moc/third_party/sven/data_eval/human_eval
cd "$ROOT/src"
for m in ${METHODS:-n t}; do
  echo "===== HumanEval method $m (off vs harden) ====="
  python -u moc_humaneval.py --method $m --modes off harden \
    --he_dir "$HE" --num_samples 1 --temp 0 \
    --out "$ROOT/generations/humaneval_${m}.json"
done
echo "HUMANEVAL_DONE"
