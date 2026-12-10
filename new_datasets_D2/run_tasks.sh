#!/usr/bin/env bash
# Run the commands in a task file one after another, skipping runs whose metrics.json already exists.
# Usage:  bash run_tasks.sh tasks_final.txt [first_line last_line]      (line range lets you split the file across jobs)
set -uo pipefail
cd "$(dirname "$0")"
F=$1; A=${2:-1}; B=${3:-$(wc -l < "$F")}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
sed -n "${A},${B}p" "$F" | while read -r CMD; do
  OUT=${CMD##*--out_dir=}
  [ -f "$OUT/metrics.json" ] && { echo "skip $OUT"; continue; }
  mkdir -p "$OUT"; echo "run  $OUT"
  $CMD > "$OUT/train.log" 2>&1 || echo "FAILED $OUT (see $OUT/train.log)"
done
