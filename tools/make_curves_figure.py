#!/usr/bin/env python3
"""Figure 5 — precision–recall and F-measure curves, rendered at 300 dpi.

    python tools/make_curves_figure.py \
        --run ours=runs/main_b4_s0/preds --run base=runs/abl_base_s0/preds \
        --gt data/COD/Test --split COD10K NC4K CAMO --out figures/curves.png

The script reads prediction PNGs (from ``tools/predict.py``) and ground-truth masks,
recomputes the curves with ``terpnet.metrics`` and lays out one column per dataset
(PR on top, F-measure below). Every curve in the output corresponds to a run whose
predictions are on disk, so the figure never displays a method that was not evaluated.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402

from terpnet.metrics import fmeasure_curve, pr_curve   # noqa: E402

COLORS = ["crimson", "tab:blue", "tab:green", "tab:orange", "tab:purple"]


def load_gray(path, size=None):
    im = Image.open(path).convert("L")
    if size is not None:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im, np.float32) / 255.0


def accumulate(pred_dir, gt_dir, n_thr=256):
    rec = np.zeros(n_thr)
    pre = np.zeros(n_thr)
    fm = np.zeros(n_thr)
    n = 0
    for f in sorted(os.listdir(pred_dir)):
        if not f.lower().endswith(".png"):
            continue
        gt_path = os.path.join(gt_dir, os.path.splitext(f)[0] + ".png")
        if not os.path.exists(gt_path):
            continue
        pred = load_gray(os.path.join(pred_dir, f))
        gt = Image.open(gt_path).convert("L")
        if gt.size != (pred.shape[1], pred.shape[0]):
            gt = gt.resize((pred.shape[1], pred.shape[0]), Image.BILINEAR)
        gt = (np.asarray(gt, np.float32) / 255.0 > 0.5).astype(np.float32)
        r, p = pr_curve(pred, gt, n_thr)
        rec += r
        pre += p
        fm += fmeasure_curve(pred, gt, n_thr)
        n += 1
    if n == 0:
        raise SystemExit(f"no overlapping prediction/mask pairs in {pred_dir}")
    return rec / n, pre / n, fm / n, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label=prediction-dir, repeatable")
    ap.add_argument("--gt", required=True, help="root containing <split>/GT")
    ap.add_argument("--split", nargs="+", default=["CAMO", "COD10K", "NC4K"])
    ap.add_argument("--out", default="figures/curves.png")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()

    runs = []
    for spec in a.run:
        label, pdir = spec.split("=", 1)
        runs.append((label, pdir))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    fig, axes = plt.subplots(2, len(a.split), figsize=(4.0 * len(a.split), 6.0),
                             squeeze=False)
    for col, sp in enumerate(a.split):
        gt_dir = os.path.join(a.gt, sp, "GT")
        for i, (label, pdir) in enumerate(runs):
            sub = os.path.join(pdir, sp)
            if not os.path.isdir(sub):
                continue
            rec, pre, fm, n = accumulate(sub, gt_dir)
            c = COLORS[i % len(COLORS)]
            axes[0, col].plot(rec, pre, color=c, lw=1.4, label=f"{label} (n={n})")
            axes[1, col].plot(np.linspace(0, 1, len(fm)), fm, color=c, lw=1.4)
        axes[0, col].set_title(sp, fontsize=10)
        axes[0, col].set_xlabel("Recall")
        axes[0, col].set_ylabel("Precision")
        axes[0, col].set_xlim(0, 1.02)
        axes[0, col].set_ylim(0, 1.02)
        axes[1, col].set_xlabel("Threshold")
        axes[1, col].set_ylabel(r"$F_\beta^{\,w}$")
        axes[1, col].set_xlim(0, 1)
        axes[1, col].set_ylim(0, 1.02)
        for r in (0, 1):
            axes[r, col].grid(alpha=0.3, ls=":")
        if col == 0:
            axes[0, col].legend(fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi)
    print(f"[out] {a.out}")


if __name__ == "__main__":
    main()
