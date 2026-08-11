#!/usr/bin/env bash
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=$1
set -uo pipefail
ROOT=/home/wyu3/workspace/moc/code
python -u "$ROOT/src/get_representation.py" \
  --model_name Qwen/Qwen2.5-Coder-3B --data_root "$ROOT/data/sven" \
  --save_path "$ROOT/representations/Qwen2.5-Coder-3B_last${2}" \
  --few_shot_pairs 2 --pool lastk_mean --last_k $2 --splits train val
echo "REEXTRACT_last${2}_DONE"
