#!/usr/bin/env python3
"""Dump per-image probability maps for one split, for figures and post-hoc metrics.

    python tools/predict.py --cfg experiments/config_b4.json \
        --ckpt experiments/runs/main_b4_s0/last.pth --split COD10K \
        --out runs/main_b4_s0/preds/COD10K

Each prediction is written as an 8-bit PNG (0-255) with the same stem as the ground
truth, so the figure scripts and any external metric implementation can read it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from terpnet.engine import build_model, make_test_loader, predict_logits, load_evaluation_weights   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="COD10K")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tta", action="store_true")
    a = ap.parse_args()

    cfg = json.load(open(a.cfg))
    cfg["data"]["tta"] = a.tta or cfg["data"].get("tta", False)
    model = build_model(cfg, a.device)
    load_evaluation_weights(model, a.ckpt)
    model.eval()
    os.makedirs(a.out, exist_ok=True)

    loader = make_test_loader(cfg, a.split)
    n = 0
    with torch.no_grad():
        for x, _y, names in loader:
            logits = predict_logits(model, x.to(a.device)).cpu()
            prob = torch.sigmoid(logits)[:, 0].numpy()
            for p, name in zip(prob, names):
                stem = os.path.splitext(os.path.basename(name))[0]
                Image.fromarray((p * 255).round().astype(np.uint8)).save(
                    os.path.join(a.out, stem + ".png"))
                n += 1
    print(f"[predict] {n} maps -> {a.out}")


if __name__ == "__main__":
    main()
