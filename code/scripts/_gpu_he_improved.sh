#!/usr/bin/env bash
# args: GPU TAU LAMBDA CLIP OUTSUFFIX
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=$1
export TOKENIZERS_PARALLELISM=false
set -uo pipefail
ROOT=/home/wyu3/workspace/moc/code
HE=/home/wyu3/workspace/moc/third_party/sven/data_eval/human_eval
cd "$ROOT/src"
python -u moc_humaneval.py --method t --modes off harden \
  --he_dir "$HE" --num_samples 1 --temp 0 \
  --gate_threshold $2 --lambda_coef $3 --max_delta_norm $4 --unit_normalize \
  --out "$ROOT/generations/humaneval_t_improved_$5.json"
echo "HE_IMPROVED_$5_DONE"
