"""Cost–accuracy figure (Fig. 6 of the paper).

Puts the model on the conventional efficiency plane: arithmetic cost on a logarithmic
axis against COD10K S_alpha, using published values only (no re-training). A model is on
the Pareto staircase if no other model is both cheaper and more accurate.

    python tools/make_efficiency_figure.py --out figures/efficiency.png

Every point carries the source of its numbers in ``DATA``; change them only together with
the manuscript table they come from.
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, GFLOPs, COD10K S_alpha, input size, filled?, source tag)
DATA = [
    ("DGNet-S",      1.20, 0.810, 352, True,  "DGNet"),
    ("TERPNet",     11.3,  0.826, 352, True,  "ours"),
    ("C2FNet",      26.17, 0.813, 352, True,  "tab"),
    ("FEDER",       23.98, 0.851, 352, True,  "tab"),
    ("FSEL",        54.73, 0.873, 352, True,  "tab"),
    ("HitNet",      56.55, 0.868, 352, True,  "tab"),
    ("BGNet",       93.30, 0.831, 520, False, "tab"),
    ("ZoomNet",    203.50, 0.838, 473, False, "tab"),
    ("FSPNet",     283.31, 0.851, 352, True,  "tab"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/efficiency.png")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))

    # Pareto staircase over all points (cheaper -> better, higher S_alpha -> better)
    pts = sorted([(d[1], d[2]) for d in DATA])
    stair, best = [], -1.0
    for g, s in pts:
        if s > best:
            stair.append((g, s))
            best = s
    ax.step([p[0] for p in stair], [p[1] for p in stair], where="post",
            color="0.6", lw=1.0, ls="--", zorder=1, label="Pareto staircase")

    for label, g, s, size, filled, tag in DATA:
        if tag == "ours":
            ax.scatter(g, s, s=110, marker="*", color="crimson", zorder=5,
                       edgecolor="black", linewidth=0.4, label="TERPNet (this work)")
            ax.annotate(f"{label}\n{g:.1f} G / {s:.3f}", (g, s),
                        textcoords="offset points", xytext=(8, -14),
                        fontsize=8, color="crimson", fontweight="bold")
        else:
            ax.scatter(g, s, s=46, marker="o" if filled else "s",
                       facecolor="tab:blue" if filled else "white",
                       edgecolor="tab:blue", linewidth=1.0, zorder=4)
            dx, ha = (-8, "right") if g > 150 else (6, "left")
            ax.annotate(f"{label}", (g, s), textcoords="offset points",
                        xytext=(dx, 6), fontsize=7.5, color="0.25", ha=ha)

    ax.set_xscale("log")
    ax.set_xlabel("GFLOPs (log scale), single 352²-520² input")
    ax.set_ylabel(r"COD10K-Test $S_\alpha$")
    ax.set_title("Cost versus accuracy on COD10K; filled circles at 352², "
                 "squares at 473–520²", fontsize=9)
    ax.grid(alpha=0.3, which="both", ls=":")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_ylim(0.80, 0.885)
    ax.set_xlim(0.8, 420)
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi)
    print(f"[out] {a.out}")

    print("\nPareto staircase (cheapest first):")
    for g, s in stair:
        print(f"  {g:7.2f} G -> S_alpha {s:.3f}")


if __name__ == "__main__":
    main()
