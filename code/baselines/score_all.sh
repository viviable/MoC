#!/usr/bin/env bash
# Score every baseline run against the shared unsteered reference in one pass.
#
#   ./score_all.sh <model> <out_dir> <run_tag> [<run_tag> ...]
#
# Each run_tag is a directory under runs/<model>/. The unsteered run is paired
# with every tag under that tag's own system name, which is what the scorer
# needs to form the harden-vs-off delta; its scans are shared through the
# content-addressed cache, so it is only scanned once.
set -euo pipefail
MODEL="${1:?model}"; shift
OUT="${1:?out dir}"; shift
RUNS="runs/$MODEL"
REF="${REF:-$RUNS/unsteered}"

args=()
for tag in "$@"; do
  [ -d "$RUNS/$tag" ] || { echo "missing $RUNS/$tag" >&2; exit 1; }
  args+=("$tag=$RUNS/$tag" "$tag=$REF")
done
exec "$(dirname "$0")/score_runs.sh" "$OUT" "${args[@]}"
