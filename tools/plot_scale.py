"""Draw two single-axis scientific plots from the full eight-seed scale experiment."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .75,
                     "legend.frameon": False, "axes.labelpad": 6, "xtick.major.size": 3,
                     "ytick.major.size": 3, "axes.edgecolor": "#475765"})
INK, ACCENT, SOFT = "#174366", "#B24A20", "#7797AE"


def export(fig, path, rows):
    fig.canvas.draw()
    fig.savefig(f"{path}.pdf", facecolor="white")
    fig.savefig(f"{path}.svg", facecolor="white")
    fig.savefig(f"{path}.png", dpi=600, facecolor="white")
    with path.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)
    plt.close(fig)


def calibration(runs, out, seeds):
    x, y, names = None, [], None
    for seed in seeds:
        with (runs / f"seed_{seed}" / "adaptive" / "NC4K.csv").open() as f:
            items = list(csv.DictReader(f))
        actual = np.array([float(r["foreground"]) for r in items])
        ids = [r["name"] for r in items]
        if x is None:
            x, names = actual, ids
        if names != ids or not np.array_equal(x, actual) or len(actual) != 4121:
            raise ValueError("NC4K image order or mask mismatch")
        y.append([float(r["proxy"]) for r in items])
    y = np.asarray(y)
    groups = np.array_split(np.argsort(x, kind="stable"), 10)
    means = np.array([x[idx].mean() for idx in groups])
    values = np.stack([y[:, idx].mean(axis=1) for idx in groups])
    upper = np.ceil(max(means.max(), values.max()) * 10 + .3) / 10
    fig, ax = plt.subplots(figsize=(152/25.4, 80/25.4))
    fig.subplots_adjust(left=.13, bottom=.20, right=.96, top=.94)
    ax.plot([0, upper], [0, upper], color="#8A949E", linestyle="--", lw=1,
            label="Exact agreement")
    for j in range(len(seeds)):
        ax.scatter(means, values[:, j], color=SOFT, s=12, alpha=.72, edgecolors="none",
                   label="Individual fit" if j == 0 else None)
    ax.plot(means, values.mean(1), "o-", lw=1.4, color=INK, markersize=4,
            label="Mean across fits")
    ax.set(xlim=(0, upper), ylim=(0, upper), xlabel="Annotated foreground fraction",
           ylabel="Predicted foreground fraction")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.legend(loc="upper left", fontsize=8)
    rows = [["decile", "images", "true_mean", "fitted_mean", *[f"seed_{s}" for s in seeds]]]
    for i, idx in enumerate(groups):
        rows.append([i+1, len(idx), means[i], values[i].mean(), *values[i]])
    export(fig, out / "area_calibration", rows)


def paired(stats, out):
    data = stats["splits"]["NC4K"]["S_alpha"]["paired"]
    fig, ax = plt.subplots(figsize=(152/25.4, 65/25.4))
    fig.subplots_adjust(left=.235, bottom=.24, right=.96, top=.96)
    ax.axvline(0, color="#86929B", lw=.9, ls="--")
    rows = [["control", "mean", "lower", "upper", *[f"seed_{s}" for s in stats["seeds"]]]]
    for i, arm in enumerate(("fixed", "insert", "multiply")):
        y = 2 - i
        rec = data[arm]
        lo, hi = rec["ci95"]
        vals = np.array(rec["values"])
        rows.append([arm, rec["mean"], lo, hi, *vals])
        ax.scatter(vals, y+.08+np.linspace(0,.23,len(vals)), color=SOFT, s=16, linewidths=0)
        ax.hlines(y-.12, lo, hi, color=INK, lw=1.4)
        ax.vlines([lo, hi], y-.18, y-.06, color=INK, lw=1.2)
        ax.scatter([rec["mean"]], [y-.12], color=ACCENT, marker="D", s=26, zorder=3)
    ax.set_yticks([2, 1, 0], ["Equal mixture", "Insertion", "Multiplication"])
    ax.set(ylim=(-.45, 2.55), xlabel="NC4K structure measure, adaptive minus control")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.margins(x=.09)
    export(fig, out / "paired_differences", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stats = json.loads((args.runs / "statistics.json").read_text())
    if stats["seeds"] != list(range(8)):
        raise ValueError("Expected all eight paired seeds")
    args.out.mkdir(exist_ok=True, parents=True)
    calibration(args.runs, args.out, stats["seeds"])
    paired(stats, args.out)
