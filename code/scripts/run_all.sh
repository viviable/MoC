#!/usr/bin/env bash
# End-to-end MoC pipeline. Run the whole thing, or pass a step name to run just one:
#
#   ./run_all.sh                  # all steps in order
#   ./run_all.sh repr             # only step 1
#   ./run_all.sh probe            # only step 2
#   ./run_all.sh test_probe       # only step 3
#   ./run_all.sh corrections      # only step 4 (all four methods)
#   ./run_all.sh generate         # only step 5 (harden + weaken)
#
# Knobs (override via env):
#   MODEL          HF id or local path of the code LLM (default Qwen/Qwen2.5-Coder-7B)
#   TAG            short name used in output dirs   (default basename of MODEL)
#   FEW_SHOT       # of paired few-shot examples    (default 2)
#   KIND           probe type: linear|linear_pca|mlp (default linear)
#   LAYERS         space-separated layer indices for probe search
#                    (default: unset -> search the whole stack at LAYER_STRIDE)
#   LAYER_STRIDE   stride used when LAYERS is unset (default 2)
#   VAL_SIZE       fraction of train held out as internal val for early
#                    stopping / layer picking (default 0.2). The on-disk val
#                    files are reserved as the honest test split.
#   METHODS        correction methods to compute    (default "g n r t")
#   STEER_LAYER    block index to hook at inference (default -1 == last block)
#   GEN_METHOD     correction method used at gen-time (default n)
#   GEN_KIND       "static" (g/n/r) or "dynamic" (t) (default static)
#   MODE           harden | weaken | off            (default both harden+weaken)
#   PROMPTS        path to prompts.jsonl for step 5 (default scripts/example_prompts.jsonl)
#
# Output directories (all under code/):
#   representations/$TAG/   probes/$TAG/   corrections/$TAG/   generations/

set -euo pipefail

# Resolve project root regardless of where this is invoked from.
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

MODEL=${MODEL:-Qwen/Qwen2.5-Coder-7B}
TAG=${TAG:-$(basename "$MODEL")}
FEW_SHOT=${FEW_SHOT:-2}
KIND=${KIND:-linear}
LAYERS=${LAYERS:-""}
LAYER_STRIDE=${LAYER_STRIDE:-2}
VAL_SIZE=${VAL_SIZE:-0.2}
METHODS=${METHODS:-"g n r t"}
STEER_LAYER=${STEER_LAYER:--1}
GEN_METHOD=${GEN_METHOD:-n}
GEN_KIND=${GEN_KIND:-static}
PROMPTS=${PROMPTS:-"$ROOT/scripts/example_prompts.jsonl"}

REPR_DIR="$ROOT/representations/$TAG"
PROBE_DIR="$ROOT/probes/$TAG"
CORR_DIR="$ROOT/corrections/$TAG"
GEN_DIR="$ROOT/generations"

mkdir -p "$REPR_DIR" "$PROBE_DIR" "$CORR_DIR" "$GEN_DIR"

banner() { printf '\n\033[1;36m=== %s ===\033[0m\n' "$*"; }

# -----------------------------------------------------------------------------
step_repr() {
  banner "Step 1/5: cache per-layer hidden states for SVEN (train + val)"
  echo "MODEL=$MODEL  FEW_SHOT=$FEW_SHOT"
  echo "out: $REPR_DIR"
  python -u src/get_representation.py \
      --model_name "$MODEL" \
      --data_root  "$ROOT/data/sven" \
      --save_path  "$REPR_DIR" \
      --few_shot_pairs "$FEW_SHOT" \
      --splits train val
}

step_probe() {
  banner "Step 2/5: train per-CWE probes (search layers, pick best)"
  if [ -n "$LAYERS" ]; then
    echo "KIND=$KIND  LAYERS=$LAYERS  VAL_SIZE=$VAL_SIZE"
    LAYER_ARGS=(--layers $LAYERS)
  else
    echo "KIND=$KIND  LAYERS=auto(stride=$LAYER_STRIDE)  VAL_SIZE=$VAL_SIZE"
    LAYER_ARGS=(--layer_stride "$LAYER_STRIDE")
  fi
  echo "in:  $REPR_DIR    out: $PROBE_DIR"
  python -u src/train_probe.py \
      --repr_dir  "$REPR_DIR" \
      --save_path "$PROBE_DIR" \
      --kind      "$KIND" \
      "${LAYER_ARGS[@]}" \
      --val_size  "$VAL_SIZE" \
      --epochs    100 \
      --lr        1e-3 \
      --wd        1e-4 \
      --optimizer adam
}

step_test_probe() {
  banner "Step 3/5: evaluate probes on the held-out SVEN val split (true test)"
  echo "in: $PROBE_DIR  +  $REPR_DIR"
  python -u src/test_probe.py \
      --repr_dir  "$REPR_DIR" \
      --probe_dir "$PROBE_DIR" \
      --split     val \
      --save_path "$PROBE_DIR/test_metrics.json"
}

step_corrections() {
  banner "Step 4/5: compute correction vectors"
  echo "METHODS=$METHODS    (g=group-mean, n=normal, r=PCA-normal, t=dynamic NN)"
  echo "out: $CORR_DIR"
  for m in $METHODS; do
    echo "--- method=$m ---"
    python -u src/corrections.py \
        --repr_dir  "$REPR_DIR" \
        --probe_dir "$PROBE_DIR" \
        --save_path "$CORR_DIR" \
        --method    "$m"
  done
}

step_generate() {
  banner "Step 5/5: generate with MoC steering (hardening + weakening)"
  if [ ! -f "$PROMPTS" ]; then
    echo "Prompts file not found at $PROMPTS"
    echo "Pass PROMPTS=/path/to/prompts.jsonl  (one {\"prompt\": ...} per line)."
    return 1
  fi

  if [ "$GEN_KIND" = "static" ]; then
    CORR_ARG="$CORR_DIR/static_${GEN_METHOD}.pt"
  else
    CORR_ARG="$CORR_DIR"
  fi
  echo "MODEL=$MODEL  STEER_LAYER=$STEER_LAYER  GEN_KIND=$GEN_KIND  GEN_METHOD=$GEN_METHOD"
  echo "corrections: $CORR_ARG"
  echo "prompts: $PROMPTS"

  for MODE in ${MODE:-harden weaken}; do
    OUT="$GEN_DIR/${TAG}_${MODE}_${GEN_METHOD}.jsonl"
    echo "--- mode=$MODE -> $OUT ---"
    python -u src/moc_generate.py \
        --model_name      "$MODEL" \
        --probe_dir       "$PROBE_DIR" \
        --corrections     "$CORR_ARG" \
        --correction_kind "$GEN_KIND" \
        --steer_layer     "$STEER_LAYER" \
        --mode            "$MODE" \
        --prompts_file    "$PROMPTS" \
        --save_path       "$OUT" \
        --max_new_tokens  512
  done
}

# -----------------------------------------------------------------------------

case "${1:-all}" in
  repr|1)         step_repr ;;
  probe|2)        step_probe ;;
  test_probe|3)   step_test_probe ;;
  corrections|4)  step_corrections ;;
  generate|5)     step_generate ;;
  all)
    step_repr
    step_probe
    step_test_probe
    step_corrections
    step_generate
    ;;
  *)
    echo "Unknown step: $1"
    echo "Usage: $0 [all | repr | probe | test_probe | corrections | generate]"
    exit 2
    ;;
esac

banner "Done."
