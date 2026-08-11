#!/usr/bin/env bash
unset LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0   # single GPU: keep model+probes co-located (device_map=auto else splits across all 4)
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-3B}
TAG=${TAG:-$(basename "$MODEL")}
ROOT=/home/wyu3/workspace/moc/code
METHOD=${METHOD:-n}
KIND=${KIND:-static}            # static | dynamic
STEER_LAYER=${STEER_LAYER:--1}
PROMPTS=${PROMPTS:-"$ROOT/prompts/sven_val_completion.jsonl"}
MAXNT=${MAXNT:-200}
REPPEN=${REPPEN:-1.15}
MODES=${MODES:-"off harden weaken"}

if [ "$KIND" = "static" ]; then
  CORR="$ROOT/corrections/$TAG/static_${METHOD}.pt"
else
  CORR="$ROOT/corrections/$TAG"
fi
cd "$ROOT/src"
for MODE in $MODES; do
  OUT="$ROOT/generations/${TAG}_${MODE}_${METHOD}.jsonl"
  echo "=== mode=$MODE method=$METHOD kind=$KIND -> $OUT ==="
  python -u moc_generate.py \
    --model_name "$MODEL" \
    --probe_dir "$ROOT/probes/$TAG" \
    --corrections "$CORR" \
    --correction_kind "$KIND" \
    --steer_layer "$STEER_LAYER" \
    --mode "$MODE" \
    --prompts_file "$PROMPTS" \
    --save_path "$OUT" \
    --max_new_tokens "$MAXNT" \
    --repetition_penalty "$REPPEN"
done
