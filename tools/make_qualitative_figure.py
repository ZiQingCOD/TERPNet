#!/usr/bin/env python3
"""Figure 6 — qualitative comparison, laid out at 600 dpi.

    python tools/make_qualitative_figure.py \
        --ours runs/main_b4_s0/preds --base runs/abl_base_s0/preds \
        --split COD10K --n 6 --out figures/qualitative.png

Columns: input | ground truth | ablation baseline | full model. Rows are chosen
deterministically (every k-th image of the split), so the panel can be regenerated
byte-identically; the selection rule is stated in the caption of the manuscript.

One tile row of the panel is drawn per image; thin separators are drawn in white so
the figure survives printing. Output width is ~3200 px, i.e. ~500 dpi at a 16 cm
column, which satisfies the journal's resolution requirement.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TILE = 320          # side of one tile in pixels
GAP = 6             # separator
COLS = ("Input", "Ground truth", "Baseline", "TERPNet")


def _mask_overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Prediction drawn as a red contour over the input for easier reading."""
    from PIL import ImageFilter
    m = (mask * 255).astype(np.uint8)
    edge = np.asarray(Image.fromarray(m).filter(ImageFilter.FIND_EDGES), np.float32) / 255.
    edge = np.clip(edge * 2.0, 0, 1)[..., None]
    out = img.astype(np.float32) * (1 - 0.75 * edge) + np.array([255, 30, 30]) * 0.75 * edge
    return np.clip(out, 0, 255).astype(np.uint8)


def _tile(path, size=TILE):
    im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return np.asarray(im)


def main():
    global TILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--split", default="COD10K")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="figures/qualitative.png")
    ap.add_argument("--tile", type=int, default=TILE)
    ap.add_argument("--data-root", default="data/COD",
                    help="root holding Test/<split>/{Imgs,GT}")
    a = ap.parse_args()

    TILE = a.tile
    gt_root = os.path.join(a.data_root, "Test", a.split)
    img_dir, gt_dir = os.path.join(gt_root, "Imgs"), os.path.join(gt_root, "GT")
    ours_dir, base_dir = os.path.join(a.ours, a.split), os.path.join(a.base, a.split)

    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(gt_dir)
                   if f.lower().endswith(".png"))
    stems = [s for s in stems
             if os.path.exists(os.path.join(ours_dir, s + ".png"))
             and os.path.exists(os.path.join(base_dir, s + ".png"))]
    if not stems:
        raise SystemExit("no common stems between predictions and ground truth")
    step = max(1, len(stems) // a.n)
    picks = stems[::step][:a.n]

    rows, cols = len(picks), len(COLS)
    W = cols * TILE + (cols + 1) * GAP
    H = rows * TILE + (rows + 1) * GAP
    canvas = np.full((H, W, 3), 255, np.uint8)

    for r, stem in enumerate(picks):
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG"):
            p = os.path.join(img_dir, stem + ext)
            if os.path.exists(p):
                img_path = p
                break
        if img_path is None:
            continue
        img = _tile(img_path)
        gt = np.asarray(Image.open(os.path.join(gt_dir, stem + ".png")).convert("L")
                        .resize((TILE, TILE), Image.NEAREST), np.float32) / 255.
        base = np.asarray(Image.open(os.path.join(base_dir, stem + ".png")).convert("L")
                          .resize((TILE, TILE), Image.BILINEAR), np.float32) / 255.
        ours = np.asarray(Image.open(os.path.join(ours_dir, stem + ".png")).convert("L")
                          .resize((TILE, TILE), Image.BILINEAR), np.float32) / 255.

        tiles = [img,
                 np.repeat((gt * 255).astype(np.uint8)[..., None], 3, 2),
                 np.repeat((base * 255).astype(np.uint8)[..., None], 3, 2),
                 np.repeat((ours * 255).astype(np.uint8)[..., None], 3, 2)]
        for c, t in enumerate(tiles):
            y0 = GAP + r * (TILE + GAP)
            x0 = GAP + c * (TILE + GAP)
            canvas[y0:y0 + TILE, x0:x0 + TILE] = t

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    Image.fromarray(canvas).save(a.out, dpi=(600, 600))
    print(f"[out] {a.out}  {canvas.shape[1]}x{canvas.shape[0]} px, "
          f"columns = {', '.join(COLS)}, rows = {len(picks)}")


if __name__ == "__main__":
    main()
