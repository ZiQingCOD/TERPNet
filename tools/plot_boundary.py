"""Draw boundary operator, paired BF contrasts and ordered held-out examples."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

from tools.plot_spatial import export, paired, INK, ACCENT


def mechanism(out):
    fig = plt.figure(figsize=(174/25.4, 83/25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0,174), ylim=(0,83))
    ax.axis("off")
    rows = [["block", "definition"]]

    def box(x,y,w,title,detail,learned=False):
        rows.append([title,detail])
        ink = ACCENT if learned else INK
        ax.add_patch(Rectangle((x,y),w,17,linewidth=.85,edgecolor=ink,
                               facecolor="#FFF3E8" if learned else "#EDF4F8"))
        for t,h,font in ((title,11.5,"bold"),(detail,5.1,"normal")):
            ax.text(x+w/2,y+h,t,va="center",ha="center",color=ink,fontsize=8.4,weight=font)

    def arrow(x,y,X,Y):
        ax.add_patch(FancyArrowPatch((x,y),(X,Y),color=INK,linewidth=.85,
                                     arrowstyle="-|>",mutation_scale=8,shrinkA=.4,shrinkB=.7))
    box(1,64,50,"Image detail","16 subpixel residuals")
    box(62,64,50,"Texture","Features and residuals")
    box(123,64,50,"Decoder","Pooled probability P")
    box(45,43,84,"Shared detail features","Two convolutions at stride four",True)
    arrow(26,64,45,52)
    arrow(87,64,87,60)
    arrow(148,64,129,52)
    box(1,22,50,"Band probability B","Sigmoid readout",True)
    box(62,22,50,"Signed field D","Tanh readout",True)
    box(123,22,50,"Amplitude s","From B, |D| and 4P(1−P)",True)
    arrow(58,43,38,39)
    arrow(87,43,87,39)
    arrow(112,30.5,123,30.5)
    ax.plot([26,26,148,148],[22,19.5,19.5,22],lw=.7,color=INK)
    ax.plot([87,87],[22,19.5],lw=.7,color=INK)
    arrow(87,19.5,87,14.9)
    ax.text(87,11.5,"Corrected logit = decoder logit + s × B × D",
            fontsize=9.5,weight="bold",ha="center",va="center",color=INK)
    ax.text(87,4.7,"Uniform control replaces B by mean(B |D|) / mean(|D|)",
            fontsize=8.5,ha="center",va="center",color=INK)
    export(fig,out/"mechanism",rows)


def examples(src,out,audit):
    fields = dict(truth="Annotation",edge="Band B",change="Correction",off="Before",model="After")
    rows = [["name", "field", "min", "mean", "max"]]
    with np.load(src) as z:
        fig,axes=plt.subplots(3,5,figsize=(174/25.4,110/25.4))
        fig.subplots_adjust(left=.085,bottom=.023,right=.992,top=.914,wspace=.055,hspace=.055)
        for j,(field,label) in enumerate(fields.items()):
            axes[0,j].set_title(label,fontsize=9,pad=5)
            for i,name in enumerate(z["names"]):
                ax=axes[i,j]
                v=z[field][i]
                opts = dict(vmin=-4,vmax=4,cmap="RdBu_r") if field=="change" else dict(vmin=0,vmax=1,cmap="viridis")
                ax.imshow(v,interpolation="nearest",**opts)
                ax.set(xticks=[],yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if j==0:
                    ax.set_ylabel(Path(name).stem,rotation=0,rotation_mode="anchor",va="center",ha="right",labelpad=4)
                rows.append([name,field,v.min(),v.mean(),v.max()])
        if audit:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            audit.mkdir(exist_ok=True,parents=True)
            require_matplotlib_panel_alignment(fig,json_out=audit/"alignment.json",overlay_svg=audit/"alignment.svg")
        export(fig,out/"examples",rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("summary","examples","audit","out"):
        p.add_argument("--"+name,type=Path,required=name=="out")
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    mechanism(a.out)
    if a.examples:
        examples(a.examples,a.out,a.audit)
    if a.summary:
        data=json.loads((a.summary/"statistics.json").read_text())
        seeds=data["seeds"]
        if seeds!=list(range(30,36)):
            raise ValueError("Expected six complete seed pairs")
        table=data["milestones"]["30"]
        contrasts={k:table[k]["boundary_F"]["boundary_minus"]["uniform"]
                   for k in ("Macro","NC4K","COD10K","CAMO","CHAMELEON")}
        paired(contrasts,seeds,a.out/"trained","Boundary F, spatial minus uniform gate",width_mm=174)
        names=dict(off="Off",uniform="Uniform",shift="Shift",fixed="Fixed strength",no_detail="No high-pass")
        iv=table["Macro"]["boundary_F"]["interventions"]
        paired({v:iv[k] for k,v in names.items()},seeds,a.out/"interventions",
               "Macro boundary F, intervention minus intact",width_mm=174)


if __name__=="__main__":
    main()
