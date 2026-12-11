#!/bin/bash
# Detached launcher for a control batch; pass scene and prompt inputs explicitly.
# usage: launch_control.sh <config.json> <out_root> <gpu> [run_control options...]
set -eu
CFG="${1:?config}"
OUT="${2:?out root}"
GPU="${3:?gpu}"
shift 3
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
PYTHON="${GENLSDA_PYTHON:-python}"
mkdir -p logs
LOG="logs/$(basename "$OUT").gpu${GPU}.$$.log"
echo "[launch] $(date '+%F %T') cfg=$CFG out=$OUT gpu=$GPU" >> "$LOG"
setsid "$PYTHON" tools/run_control.py \
  --config "$CFG" \
  --out "$OUT" \
  --gpu "$GPU" \
  --arms baseline,full,lsda_gca \
  --review-mode single \
  "$@" \
  >> "$LOG" 2>&1 < /dev/null &
echo "[launch] pid=$! log=$LOG"
