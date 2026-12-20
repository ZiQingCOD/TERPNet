"""Draw figures using the six-seed spatial results and ordered NC4K examples."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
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
    fig.savefig(f"{path}.tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(f"{path}.png", dpi=600, facecolor="white")
    with path.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)
    plt.close(fig)


def paired(data, seeds, path, label, width_mm=152):
    n = len(data)
    fig, ax = plt.subplots(figsize=(width_mm/25.4, (23 + n*12)/25.4))
    fig.subplots_adjust(left=.25, bottom=.215, right=.965, top=.955)
    ax.axvline(0, color="#7A8790", lw=.85, ls="--")
    rows = [["label", "mean", "lower", "upper", *[f"seed_{s}" for s in seeds]]]
    for i, (name, v) in enumerate(data.items()):
        y = n-i-1
        lo, hi = v["ci95"]
        rows.append([name, v["mean"], lo, hi, *v["values"]])
        xs = np.array(v["values"])*1000
        ax.scatter(xs, y+np.linspace(.06, .32, len(xs)), color=SOFT, s=16, linewidths=0)
        ax.hlines(y-.125, 1000*lo, 1000*hi, color=INK, lw=1.25)
        ax.vlines([1000*lo, 1000*hi], y-.19, y-.06, color=INK, lw=1.1)
        ax.scatter([1000*v["mean"]], [y-.125], color=ACCENT, marker="D", s=22, zorder=3)
    ax.set_yticks(np.arange(n)[::-1], list(data))
    ax.set(ylim=(-.45, n-.48), xlabel=label+"   (× 0.001)")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.margins(x=.06)
    export(fig, path, rows)


def examples(source, out, audit):
    fields = {"reference": "Annotation", "coarse": "Coarse P", "insertion": "Insertion A",
              "local": "Local fit", "mean": "Mean fit"}
    with np.load(source) as z:
        names = z["names"]
        fig, axes = plt.subplots(3, 5, figsize=(152/25.4, 97/25.4))
        fig.subplots_adjust(left=.085, bottom=.022, right=.992, top=.912, wspace=.055, hspace=.055)
        rows = [["name", "field", "height", "width", "min", "mean", "max"]]
        for j, (field, label) in enumerate(fields.items()):
            axes[0, j].set_title(label, fontsize=9, pad=5)
            for i, name in enumerate(names):
                x = z[field][i]
                ax = axes[i, j]
                ax.imshow(x, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if not j:
                    ax.set_ylabel(Path(name).stem, rotation=0, va="center", ha="right", labelpad=3)
                rows.append([name, field, *x.shape, x.min(), x.mean(), x.max()])
        if audit:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            audit.mkdir(exist_ok=True, parents=True)
            require_matplotlib_panel_alignment(fig, json_out=audit/"alignment.json",
                                               overlay_svg=audit/"alignment.svg")
        export(fig, out/"examples", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--examples", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    stats = json.loads((a.runs/"statistics.json").read_text())
    seeds = stats["seeds"]
    if seeds != list(range(10, 16)):
        raise ValueError("Expected all six seeds")
    a.out.mkdir(exist_ok=True, parents=True)
    if a.examples:
        examples(a.examples, a.out, a.audit)
    data = {sp: d["S_alpha"]["local_minus"]["mean"] for sp, d in stats["splits"].items()}
    paired(data, seeds, a.out/"retrained", "Structure measure, local minus mean fit")
    names = ["Spatial mean", "Half shift", "No texture", "No uncertainty", "No range"]
    modes = ["spatial_mean", "spatial_shift", "spatial_no_texture", "spatial_no_uncertainty", "spatial_no_range"]
    data = {name: stats["interventions"][m]["S_alpha"]["intact_minus"] for name, m in zip(names, modes)}
    paired(data, seeds, a.out/"fixed", "NC4K structure measure, intact minus intervention")


if __name__ == "__main__":
    main()
