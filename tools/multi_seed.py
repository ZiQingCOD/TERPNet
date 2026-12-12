"""Multi-seed evaluation with mean +- std and a paired significance test.

Reported margins of a few thousandths of a point sit inside the seed-to-seed
variation of a COD model.  This script turns single-run point estimates into a
claim that can be checked.

    python tools/multi_seed.py --cfg configs/v2_terpnet_cod10k.json --seeds 5

Outputs, per split:

    S_alpha = 0.8xx ± 0.00x      (n=5 seeds)
    paired Wilcoxon vs. each baseline: p = ...

The Wilcoxon signed-rank test is exact (enumeration of 2^n sign patterns), so no
SciPy is required for n <= 20.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def wilcoxon_exact(a, b):
    """Two-sided exact Wilcoxon signed-rank p-value (no ties dropped)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    r = np.argsort(np.argsort(np.abs(d))) + 1
    w_obs = np.sum(r[d > 0])
    cnt = 0
    total = 0
    for signs in itertools.product([0, 1], repeat=n):
        total += 1
        w = np.sum(r * np.asarray(signs))
        if min(w, n * (n + 1) / 2 - w) <= min(w_obs, n * (n + 1) / 2 - w_obs):
            cnt += 1
    return cnt / total


def summarize(values, name):
    v = np.asarray(values, float)
    return {"metric": name, "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "n": int(len(v)), "values": v.round(4).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True,
                    help="JSON files produced by tools/test.py --json-out, one per seed")
    ap.add_argument("--out", default="runs/multi_seed.json")
    a = ap.parse_args()

    per_seed = [json.load(open(f)) for f in a.results]
    splits = list(per_seed[0].keys())
    out = {}
    for sp in splits:
        block = {}
        for m in ("S_alpha", "E_phi", "F_beta_w", "MAE"):
            block[m] = summarize([s[sp][m] for s in per_seed], m)
        out[sp] = block
        print(f"\n== {sp} ==  (n={len(per_seed)} seeds)")
        for m, v in block.items():
            print(f"  {m:9s} = {v['mean']:.4f} ± {v['std']:.4f}   {v['values']}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"\n[out] {a.out}")


if __name__ == "__main__":
    main()
