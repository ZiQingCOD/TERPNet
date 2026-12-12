#!/usr/bin/env bash
# Train the reported configuration for SEEDS seeds and evaluate the three benchmarks.
set -euo pipefail
CFG=${CFG:-configs/terpnet_cod.json}
SEEDS=${SEEDS:-0}
VAL=${VAL:-0.1}
for s in $(seq 0 $((SEEDS-1))); do
  python tools/train.py --cfg "$CFG" --seed "$s" --val-split "$VAL" --out "runs/s$s"
  python tools/test.py  --cfg "$CFG" --ckpt "runs/s$s/best.pth" \
      --splits CAMO COD10K NC4K --json-out "runs/s$s/test.json"
done
if [ "$SEEDS" -gt 1 ]; then python tools/multi_seed.py --results runs/s*/test.json; fi
