"""Figure 5 — per-method S_alpha and MAE across the three benchmarks.

    python tools/make_metric_figure.py --out figures/metrics.png

Every number here is transcribed from Tables 1–3 of the manuscript; the figure adds
no measurement. It replaces the earlier precision–recall panel, whose curves
overlapped and could not be regenerated from the released predictions of the
comparison methods. Update this table together with the manuscript tables.
"""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# method: (CAMO Sa, COD10K Sa, NC4K Sa, CAMO MAE, COD10K MAE, NC4K MAE, block)
DATA = {
    "SINet":        (0.745, 0.776, 0.808, 0.092, 0.043, 0.058, "old"),
    "PraNet":       (0.769, 0.789, 0.822, 0.094, 0.045, 0.059, "old"),
    "PFNet":        (0.782, 0.800, 0.829, 0.085, 0.040, 0.053, "old"),
    "LSR":          (0.708, 0.760, 0.797, 0.105, 0.045, 0.061, "old"),
    "C2FNet":       (0.796, 0.813, 0.838, 0.080, 0.036, 0.049, "old"),
    "BGNet":        (0.812, 0.831, 0.851, 0.073, 0.033, 0.044, "old"),
    "SINet-V2":     (0.820, 0.815, 0.847, 0.070, 0.037, 0.048, "old"),
    "DGNet":        (0.838, 0.822, 0.857, 0.058, 0.033, 0.042, "old"),
    "ZoomNet":      (None,  0.838, 0.853, None,  0.029, 0.043, "new"),
    "FSPNet":       (None,  0.851, 0.879, None,  0.026, 0.035, "new"),
    "HitNet":       (None,  0.868, 0.870, None,  0.024, 0.039, "new"),
    "CamoFormer":   (None,  0.869, 0.892, None,  0.023, 0.030, "new"),
    "FSEL":         (None,  0.873, 0.892, None,  0.021, 0.030, "new"),
    "ESCNet":       (None,  0.873, 0.892, None,  0.021, 0.028, "new"),
    "CamoDiffusion": (0.879, 0.880, 0.892, 0.042, 0.020, 0.029, "new"),
    "TERPNet":      (0.847, 0.826, 0.859, 0.055, 0.031, 0.040, "ours"),
}
SPLITS = ("CAMO", "COD10K", "NC4K")
MARKERS = ("o", "s", "^")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/metrics.png")
    ap.add_argument("--dpi", type=int, default=400)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    names = sorted(DATA, key=lambda k: DATA[k][1])          # by COD10K S_alpha
    y = {n: i for i, n in enumerate(names)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 5.6), sharey=True)

    for n in names:
        sa = DATA[n][0:3]
        mae = DATA[n][3:6]
        ours = DATA[n][6] == "ours"
        for j, (s, m) in enumerate(zip(sa, mae)):
            style = dict(markersize=6.5, zorder=5, linestyle="none")
            if ours:
                kw = dict(color="crimson", marker=MARKERS[j], markeredgecolor="black",
                          markeredgewidth=0.4, **style)
            elif DATA[n][6] == "new":
                kw = dict(color="tab:blue", marker=MARKERS[j], markerfacecolor="none",
                          markeredgewidth=1.1, **style)
            else:
                kw = dict(color="0.45", marker=MARKERS[j], markerfacecolor="0.75",
                          markeredgewidth=0.8, **style)
            if s is not None:
                ax1.plot(s, y[n], **kw)
            if m is not None:
                ax2.plot(m, y[n], **kw)

    ax1.set_xlabel(r"COD10K / CAMO / NC4K  $S_\alpha$  (higher is better)")
    ax2.set_xlabel(r"MAE (lower is better)")
    ax1.set_xlim(0.69, 0.905)
    ax2.set_xlim(0.017, 0.108)
    ax2.invert_xaxis()
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(names, fontsize=9)
    for n in ("TERPNet",):
        ax1.get_yticklabels()[y[n]].set_color("crimson")
        ax1.get_yticklabels()[y[n]].set_fontweight("bold")
    for ax in (ax1, ax2):
        ax.grid(axis="x", alpha=0.3, ls=":")
        ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], color="0.45", marker=MARKERS[j], linestyle="none",
                          label=f"{SPLITS[j]}") for j in range(3)]
    ax1.legend(handles=handles, fontsize=8, frameon=False, loc="lower right",
               title="dataset", title_fontsize=8)
    fig.suptitle("Filled grey: 2020–2022 comparators.  Open blue: 2023–2025 methods.  "
                 "Red: TERPNet.", fontsize=8.5, y=0.995)
    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi)
    print(f"[out] {a.out}")


if __name__ == "__main__":
    main()
