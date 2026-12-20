#!/usr/bin/env bash
# Train the selected configuration for SEEDS seeds and evaluate the three benchmarks.
set -euo pipefail
CFG=${CFG:-configs/terpnet_cod.json}
SEEDS=${SEEDS:-1}
VAL=${VAL:-0.1}
if ! [[ "$SEEDS" =~ ^[1-9][0-9]*$ ]]; then echo 'SEEDS must be a positive count' >&2; exit 2; fi
ckpt=$(python -c 'import sys; print("best" if float(sys.argv[1]) > 0 else "last")' "$VAL")
results=()
for ((s=0; s<SEEDS; s++)); do
  python tools/train.py --cfg "$CFG" --seed "$s" --val-split "$VAL" --out "runs/s$s"
  python tools/test.py  --cfg "$CFG" --ckpt "runs/s$s/$ckpt.pth" \
      --splits CAMO COD10K NC4K --json-out "runs/s$s/test.json"
  results+=("runs/s$s/test.json")
done
if [ "$SEEDS" -gt 1 ]; then python tools/multi_seed.py --results "${results[@]}"; fi
