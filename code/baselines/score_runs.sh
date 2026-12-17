#!/usr/bin/env bash
# Score one or more generation runs with the Onset Steering repo's scorer,
# which replays completions through SafeCoder's own sec_eval.eval_scenario.
#
#   ./score_runs.sh <out_dir> <system>=<run_dir> [<system>=<run_dir> ...]
#
# Pass the unsteered run under the same <system> name as the method it is the
# reference for, so the scorer forms the harden-vs-off delta. One invocation can
# carry many systems; the scorer's content-addressed cache scans the shared
# unsteered run only once.
#
# SCORE_JOBS>1 first pre-scans the CWEs in that many parallel groups, which land
# in the scorer's cache, so the scoring pass below only reads them.
set -euo pipefail

ONSET_SRC="${ONSET_SRC:-/home/wyu3/workspace/onset-steering/src}"
SAFECODER_DIR="${SAFECODER_DIR:-/home/wyu3/opt/ext/SafeCoder}"
TOOLCHAINS="${TOOLCHAINS:-/home/wyu3/opt/toolchains}"
CWES="${CWES:-cwe-022 cwe-078 cwe-079 cwe-089 cwe-125 cwe-190 cwe-327 cwe-377 cwe-416 cwe-476 cwe-502 cwe-787}"
LANGS="${LANGS:-python cpp javascript go ruby java}"
NUM_BOOT="${NUM_BOOT:-1000}"
SCORE_JOBS="${SCORE_JOBS:-6}"

export JAVA_HOME="$(ls -d "$TOOLCHAINS"/jdk-* | head -1)"
export PATH="$JAVA_HOME/bin:$TOOLCHAINS/go/bin:$PATH"
export GOCACHE="${GOCACHE:-$TOOLCHAINS/.gocache}"
export GOPATH="${GOPATH:-$TOOLCHAINS/.gopath}"
export GOFLAGS=-mod=mod

OUT="$1"; shift
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"            # absolutise before cd'ing into the scorer
CACHE="$(dirname "$OUT")/_safecoder_cache"

GENS=()
for spec in "$@"; do
  name="${spec%%=*}"; dir="${spec#*=}"
  [ -f "$dir/generations.jsonl" ] || { echo "no generations.jsonl in $dir" >&2; exit 1; }
  GENS+=("$name=$(cd "$dir" && pwd)/generations.jsonl")
done

echo "[score] systems: ${GENS[*]}"
cd "$ONSET_SRC"

# ---- parallel pre-scan, sharded over CWEs, to fill the scan cache ----------
if [ "$SCORE_JOBS" -gt 1 ]; then
  read -r -a CWE_ARR <<< "$CWES"
  pids=()
  for ((j = 0; j < SCORE_JOBS; j++)); do
    shard=()
    for ((i = j; i < ${#CWE_ARR[@]}; i += SCORE_JOBS)); do shard+=("${CWE_ARR[$i]}"); done
    [ ${#shard[@]} -gt 0 ] || continue
    python score_safecoder.py --generations "${GENS[@]}" \
      --out_dir "$OUT/_prescan_$j" --safecoder_dir "$SAFECODER_DIR" \
      --cache_dir "$CACHE" --cwes "${shard[@]}" --languages $LANGS --num_boot 0 \
      > "$OUT/prescan_$j.log" 2>&1 &
    pids+=($!)
  done
  echo "[score] pre-scanning in ${#pids[@]} groups"
  fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ "$fail" = 0 ] || { echo "a pre-scan group failed, see $OUT/prescan_*.log" >&2; exit 1; }
fi

# ---- scoring pass (reads the cache) ---------------------------------------
python score_safecoder.py \
  --generations "${GENS[@]}" \
  --out_dir "$OUT" \
  --safecoder_dir "$SAFECODER_DIR" \
  --cache_dir "$CACHE" \
  --cwes $CWES \
  --languages $LANGS \
  --num_boot "$NUM_BOOT" \
  --drop_off_saturated

# the paper's main-text measure: unparseable generations counted as insecure
python sr_unp_insecure.py "$OUT" --num_boot "$NUM_BOOT"
