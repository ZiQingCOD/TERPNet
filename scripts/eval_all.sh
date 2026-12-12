#!/usr/bin/env bash
# Evaluate an existing checkpoint on the three benchmarks plus the cost report.
set -euo pipefail
CFG=${1:-configs/terpnet_cod.json}
CKPT=${2:?usage: eval_all.sh CONFIG CHECKPOINT}
python tools/test.py --cfg "$CFG" --ckpt "$CKPT" --splits CAMO COD10K NC4K \
    --json-out "$(dirname "$CKPT")/test.json"
python tools/profile.py --cfg "$CFG" --size 352
