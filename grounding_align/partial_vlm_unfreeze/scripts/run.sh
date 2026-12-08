#!/usr/bin/env bash
# Usage: bash scripts/run.sh b1 smoke 1 /absolute/dataset /absolute/output_root
set -euo pipefail
if [[ $# -ne 5 ]]; then
  printf 'Usage: bash scripts/run.sh baseline|b1|b2 smoke|train GPU DATASET_ROOT OUTPUT_ROOT\n' >&2
  exit 2
fi
VARIANT=$1
MODE=$2
GPU=$3
DATASET_ROOT=$4
OUTPUT_ROOT=$5
case "$VARIANT" in baseline|b1|b2) ;; *) exit 2 ;; esac
case "$MODE" in smoke|train) ;; *) exit 2 ;; esac
cd -- "$(dirname -- "$0")/.."
PYTHON_BIN=${PYTHON_BIN:-python}
export PYTHONUNBUFFERED=1
mkdir -p "$OUTPUT_ROOT"
LOG="$OUTPUT_ROOT/${VARIANT}_${MODE}_$(date +%Y%m%d_%H%M%S)_$$.log"
set +e
"$PYTHON_BIN" -u -m partial_vlm_unfreeze.train \
  --common configs/common.json \
  --variant "configs/$VARIANT.json" \
  --mode "$MODE" --gpu "$GPU" \
  --dataset-root "$DATASET_ROOT" --output-root "$OUTPUT_ROOT" \
  2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
printf '%s\n' "$STATUS" > "$LOG.exit_code"
printf 'Exit code: %s\nLog: %s\n' "$STATUS" "$LOG"
exit "$STATUS"
