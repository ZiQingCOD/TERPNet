"""Render the retention analysis and the ordered NC4K examples."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.plot_spatial import paired, export, INK, ACCENT, SOFT


def pilot(path, out):
    with path.open() as f:
        vals = list(csv.DictReader(f))
    assert [int(v["seed"]) for v in vals] == list(range(10, 16))
    fig, ax = plt.subplots(figsize=(174/25.4, 78/25.4))
    fig.subplots_adjust(left=.13, bottom=.207, right=.965, top=.845)
    y = np.arange(6)[::-1]
    x, z = [np.array([float(v[k]) for v in vals]) for k in ("g", "g_shift")]
    ax.hlines(y, z, x, lw=1.25, color=SOFT)
    ax.scatter(x, y, s=25, color=INK, label="Original locations", zorder=3)
    ax.scatter(z, y, s=24, color=ACCENT, marker="D", label="Half-grid shift", zorder=3)
    ax.set_yticks(y, [v["seed"] for v in vals])
    ax.set(xlabel="Mean texture multiplier", ylabel="Seed", ylim=(-.55, 5.55))
    ax.tick_params(axis="y", length=0, pad=6)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2)
    export(fig, out/"pilot", [list(vals[0]), *[list(v.values()) for v in vals]])


def examples(source, out, audit):
    fields = {"reference": "Annotation", "map_P": "Coarse P", "map_model": "Local A",
              "map_shift": "Shifted A", "model": "Prediction"}
    with np.load(source) as z:
        names = z["names"]
        fig, axes = plt.subplots(3, 5, figsize=(174/25.4, 111/25.4))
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
                    ax.set_ylabel(Path(name).stem, rotation=0, rotation_mode="anchor", va="center", ha="right", labelpad=3)
                rows.append([name, field, *x.shape, x.min(), x.mean(), x.max()])
        if audit:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            audit.mkdir(exist_ok=True, parents=True)
            require_matplotlib_panel_alignment(fig, json_out=audit/"alignment.json",
                                               overlay_svg=audit/"alignment.svg")
        export(fig, out/"examples", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("summary", "pilot", "examples", "audit", "out"):
        p.add_argument("--"+key, type=Path, required=key == "out")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    from tools.retention_diagram import diagram
    diagram(a.out)
    if a.pilot:
        pilot(a.pilot, a.out)
    if a.examples:
        examples(a.examples, a.out, a.audit)
    if a.summary:
        stats = json.loads((a.summary/"statistics.json").read_text())
        seeds = stats["seeds"]
        if seeds != list(range(20, 26)):
            raise ValueError("Expected six complete seeds")
        blocks = stats["milestones"]["30"]
        data = {sp: d["S_alpha"]["local_minus"]["uniform"] for sp, d in blocks.items()}
        paired(data, seeds, a.out/"retrained", "Structure measure, local minus uniform", width_mm=174)
        labels = dict(uniform="Uniform", shift="Half shift", unprojected="Center only",
                      fixed="Fixed 0.20", multiply="Matched")
        iv = blocks["NC4K"]["S_alpha"]["interventions"]
        data = {label: iv[m]["changed_minus_intact"] for m, label in labels.items()}
        paired(data, seeds, a.out/"fixed", "NC4K structure measure, changed minus intact", width_mm=174)


if __name__ == "__main__":
    main()
