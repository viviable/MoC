#!/usr/bin/env bash
# Inference-time MoC steering.
#   MODE=harden        # harden | weaken | off
#   CORRECTION_KIND=static (uses corrections/static_${METHOD}.pt)
#                  =dynamic (uses corrections/ as a directory of dynamic_*.pt)
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-Coder-7B}
TAG=${TAG:-$(basename "$MODEL")}
PROBE_DIR=${PROBE_DIR:-"$(dirname "$0")/../probes/$TAG"}
CORR_DIR=${CORR_DIR:-"$(dirname "$0")/../corrections/$TAG"}
METHOD=${METHOD:-n}
CORRECTION_KIND=${CORRECTION_KIND:-static}
MODE=${MODE:-harden}
PROMPTS=${PROMPTS:-"$(dirname "$0")/../prompts/example.jsonl"}
OUT=${OUT:-"$(dirname "$0")/../generations/${TAG}_${MODE}_${METHOD}.jsonl"}
STEER_LAYER=${STEER_LAYER:--1}

if [ "$CORRECTION_KIND" = "static" ]; then
    CORR_ARG="$CORR_DIR/static_${METHOD}.pt"
else
    CORR_ARG="$CORR_DIR"
fi

cd "$(dirname "$0")/../src"
python -u moc_generate.py \
    --model_name "$MODEL" \
    --probe_dir "$PROBE_DIR" \
    --corrections "$CORR_ARG" \
    --correction_kind "$CORRECTION_KIND" \
    --steer_layer "$STEER_LAYER" \
    --mode "$MODE" \
    --prompts_file "$PROMPTS" \
    --save_path "$OUT" \
    --max_new_tokens 512
