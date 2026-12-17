#!/usr/bin/env bash
# Generate the steering baselines across their main knob, on free GPUs.
#
#   ./run_sweep.sh <model> <gpu-list>
#
# The paper reports its own method at the lambda with the highest dSR_h among
# those run; each steering baseline is given the same treatment, so the table
# compares best-case against best-case.
set -euo pipefail
MODEL="${1:-QC-3B}"
GPUS="${2:-0 1 2 3 4 5 6 7}"
read -r -a G <<< "$GPUS"
i=0
next_gpu () { local g="${G[$((i % ${#G[@]}))]}"; i=$((i+1)); echo "$g"; }

run () {  # tag method method-args
  local tag=$1 method=$2 margs=$3 gpu
  gpu=$(next_gpu)
  echo "[sweep] $tag on gpu $gpu  ($margs)"
  CUDA_VISIBLE_DEVICES=$gpu nohup python3 run_generate.py --model "$MODEL" \
    --method "$method" --method-args "$margs" --mode harden --tag "$tag" \
    > "logs/gen_${MODEL}_${tag}.log" 2>&1 &
}

# Sandoval et al.: unconditional per-CWE mean-difference at the router's CWE
run sandoval-l4  sandoval '{"scale":4,"layer":-1}'
run sandoval-l8  sandoval '{"scale":8,"layer":-1}'

# Yan & Yao: CausalMD is their most effective method; LayerMD/ProbeMD included
# as the variants the paper also names.
run causalmd-k32-l4  causalmd '{"k":32,"scale":4}'
run causalmd-k32-l8  causalmd '{"k":32,"scale":8}'
run causalmd-k64-l8  causalmd '{"k":64,"scale":8}'
run probemd-k32-l8   probemd  '{"k":32,"scale":8}'
run layermd-l8       layermd  '{"scale":8}'

wait
echo "[sweep] done"
