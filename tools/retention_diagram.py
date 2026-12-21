"""Vector schematic of one stage of the learned retention mechanism."""
from matplotlib.patches import Rectangle, FancyArrowPatch
import matplotlib.pyplot as plt

from tools.plot_spatial import export, INK, ACCENT


def diagram(out):
    fig = plt.figure(figsize=(174/25.4, 84/25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 174)
    ax.set_ylim(0, 84)
    ax.axis("off")
    records = [["block", "input or operation"]]

    def box(x, y, w, label, detail, color=INK, tone="#EDF4F8"):
        records.append([label, detail])
        ax.add_patch(Rectangle((x, y), w, 17, facecolor=tone, edgecolor=color, linewidth=.8))
        ax.text(x+w/2, y+11.5, label, color=color, ha="center", va="center", weight="bold", fontsize=8.8)
        ax.text(x+w/2, y+5.2, detail, color="#213747", ha="center", va="center", fontsize=8.5)

    def arrow(a, b, color=INK):
        ax.add_patch(FancyArrowPatch(a, b, shrinkA=.25, shrinkB=.8, color=color, linewidth=.85,
                                     arrowstyle="-|>", mutation_scale=8))

    box(1, 64, 47, "Semantic features", "Probability P")
    box(63, 64, 48, "Texture features", "Initial tensor T")
    box(1, 34, 47, "Local score Q", "Range, contrast, 4PR")
    box(63, 34, 48, "Image strength s", "Learned from P, 4PR, Q", ACCENT, "#FFF2E8")
    box(126, 34, 47, "Stage input X", "Magnitude H = mean |X|")
    box(1, 3, 47, "Spatial residual z", "Remove 1, P and PH")
    box(63, 3, 48, "Allocation A", "s + s(1 − s) scaled z", ACCENT, "#FFF2E8")
    box(126, 3, 47, "Group fusion", "Apply g = R + PA")
    arrow((24.5, 64), (24.5, 51))
    ax.plot([87, 87, 37], [64, 58, 58], color=INK, linewidth=.85)
    arrow((37, 58), (37, 51))
    arrow((48, 42.5), (63, 42.5))
    arrow((24.5, 34), (24.5, 20))
    arrow((87, 34), (87, 20), ACCENT)
    arrow((48, 11.5), (63, 11.5))
    arrow((111, 11.5), (126, 11.5))
    arrow((149.5, 34), (149.5, 20))
    ax.plot([135, 135, 119, 119, 37], [34, 29, 29, 24.5, 24.5], color=INK, lw=.85)
    arrow((37, 24.5), (37, 20))
    # A white bridge marks the crossing of two independent signals.
    ax.plot([87, 87], [26.3, 22.7], color="white", lw=3)
    ax.plot([87, 87], [27, 22], color=ACCENT, lw=.85)
    ax.text(149.5, 75, "Three stages", ha="center", va="center", weight="bold", fontsize=9, color=INK)
    ax.text(149.5, 68, "Start with X = T", ha="center", va="center", fontsize=8.5, color=INK)
    arrow((149.5, 64), (149.5, 51))
    export(fig, out/"mechanism", records)
