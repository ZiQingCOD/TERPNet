#!/usr/bin/env python3
"""Turn ``experiments/results/*.json`` into the tables the paper needs.

    python experiments/aggregate.py                 # all tables
    python experiments/aggregate.py --table main    # one of: main op thr prof

Each result file is what ``tools/test.py --json-out`` writes:

    {"CAMO": {"S_alpha": .., "E_phi": .., "F_beta_w": .., "MAE": .., "n": ..}, "COD10K": {...}, "NC4K": {...}}

Outputs are Markdown blocks ready to paste into the manuscript, with mean ± s.d.
across seeds and a paired difference column for the operator comparison. No value
is invented: a missing seed is reported as missing, not imputed.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SPLITS = ("CAMO", "COD10K", "NC4K")
METRICS = ("S_alpha", "E_phi", "F_beta_w", "MAE")
LABEL = {"S_alpha": "S_α", "E_phi": "E_φ", "F_beta_w": "F_β^w", "MAE": "MAE"}


def load(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, pattern))):
        name = os.path.splitext(os.path.basename(f))[0]
        out[name] = json.load(open(f))
    return out


def agg(runs):
    """-> {split: {metric: (mean, sd, n)}}"""
    res = {}
    for sp in SPLITS:
        res[sp] = {}
        for m in METRICS:
            vals = [r[sp][m] for r in runs.values() if sp in r and m in r[sp]]
            if not vals:
                res[sp][m] = (None, None, 0)
            else:
                res[sp][m] = (st.mean(vals),
                              st.stdev(vals) if len(vals) > 1 else 0.0,
                              len(vals))
    return res


def fmt(t, digits=4):
    m, s, n = t
    if m is None:
        return "—"
    return f"{m:.{digits}f} ± {s:.{digits}f}" if n > 1 else f"{m:.{digits}f}"


def table_main():
    runs = load("main_b4_s*.json")
    print(f"\n### Table 2 replacement — TERPNet, {len(runs)} seeds "
          f"({', '.join(sorted(runs))})\n")
    if not runs:
        print("_no runs yet_")
        return
    a = agg(runs)
    print("| Split | S_α | E_φ | F_β^w | MAE | n seeds |")
    print("|---|:--:|:--:|:--:|:--:|:--:|")
    for sp in SPLITS:
        print(f"| {sp} | {fmt(a[sp]['S_alpha'])} | {fmt(a[sp]['E_phi'])} | "
              f"{fmt(a[sp]['F_beta_w'])} | {fmt(a[sp]['MAE'])} | {a[sp]['S_alpha'][2]} |")
    per_seed = {k: v for k, v in runs.items()}
    print("\nPer-seed S_α (for the appendix):\n")
    print("| seed | " + " | ".join(SPLITS) + " |")
    print("|---|" + ":--:|" * len(SPLITS))
    for name in sorted(per_seed):
        cells = " | ".join(f"{per_seed[name][sp]['S_alpha']:.4f}" for sp in SPLITS)
        print(f"| {name.split('_')[-1]} | {cells} |")


def table_op():
    base = load("main_b4_s*.json")
    mult = load("op_multiply_s*.json")
    fus = load("op_plainfus_s*.json")
    print("\n### Table 7 replacement — operator comparison (paired by seed)\n")
    for label, runs in (("insertion (main)", base), ("multiplication", mult),
                        ("concat fusion", fus)):
        if not runs:
            print(f"{label}: _no runs yet_")
            continue
        a = agg(runs)
        print(f"**{label}** — n = {a['COD10K']['S_alpha'][2]}  \n"
              f"| Split | S_α | E_φ | F_β^w | MAE |\n|---|:--:|:--:|:--:|:--:|\n"
              + "".join(f"| {sp} | {fmt(a[sp]['S_alpha'])} | {fmt(a[sp]['E_phi'])} | "
                        f"{fmt(a[sp]['F_beta_w'])} | {fmt(a[sp]['MAE'])} |\n" for sp in SPLITS))
    if base and mult:
        print("\n**Paired difference, insertion − multiplication** (same seed):\n")
        print("| seed | split | ΔS_α | ΔE_φ | ΔF_β^w | ΔMAE |")
        print("|---|:--:|--:|--:|--:|--:|")
        for s in ("0", "1", "2"):
            a = base.get(f"main_b4_s{s}")
            b = mult.get(f"op_multiply_s{s}")
            if not a or not b:
                continue
            for sp in SPLITS:
                print(f"| {s} | {sp} | {a[sp]['S_alpha']-b[sp]['S_alpha']:+.4f} | "
                      f"{a[sp]['E_phi']-b[sp]['E_phi']:+.4f} | "
                      f"{a[sp]['F_beta_w']-b[sp]['F_beta_w']:+.4f} | "
                      f"{a[sp]['MAE']-b[sp]['MAE']:+.4f} |")
        print("\nUse `tools/multi_seed.py:wilcoxon_exact` on the COD10K S_α columns "
              "for the p-value.")


def table_thr():
    runs = load("thr_*.json")
    print("\n### Table 6 replacement — gradient-label sensitivity\n")
    if not runs:
        print("_no runs yet_")
        return
    print("| label variant | COD10K S_α | E_φ | F_β^w | MAE |")
    print("|---|:--:|:--:|:--:|:--:|")
    for name in sorted(runs):
        r = runs[name]["COD10K"]
        print(f"| {name} | {r['S_alpha']:.4f} | {r['E_phi']:.4f} | "
              f"{r['F_beta_w']:.4f} | {r['MAE']:.4f} |")
    print("\n(one seed per variant; state that in the caption)")


def table_prof():
    f = os.path.join(RES, "prof_b4.json")
    print("\n### Table 5 addition — cost on the re-run hardware\n")
    if not os.path.exists(f):
        print("_no profile yet_")
        return
    rows = json.load(open(f))
    for r in rows:
        print(f"params {r['params_M']:.2f} M, {r['gflops']:.1f} GFLOPs, "
              f"{r['fps']:.1f} ± {r['fps_std']:.1f} FPS on {r['dev']} at {r['size']}²")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", choices=["main", "op", "thr", "prof", "all"], default="all")
    a = ap.parse_args()
    if a.table in ("prof", "all"):
        table_prof()
    if a.table in ("main", "all"):
        table_main()
    if a.table in ("op", "all"):
        table_op()
    if a.table in ("thr", "all"):
        table_thr()
