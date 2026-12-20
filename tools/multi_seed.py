"""Summarize result files. Paired diagnostics use experiments.paired_stats."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def wilcoxon_exact(a, b):
    """Two-sided signed-rank test conditional on nonzero absolute differences.

    Double midranks so ties are exact integers. Count subset sums by dynamic
    programming, including both signs independently for each tied observation.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 1 or a.shape != b.shape or not a.size or not np.isfinite([a, b]).all():
        raise ValueError("Expected equal-length finite paired vectors")
    d = a - b
    d = d[d != 0]
    if not d.size:
        return 1.0
    if len(d) > 100:
        raise ValueError("Exact test supports up to 100 nonzero seed pairs")
    x = np.abs(d)
    ordered = np.sort(x)
    ranks = np.searchsorted(ordered, x, "left") + np.searchsorted(ordered, x, "right") + 1
    obs, total = int(ranks[d > 0].sum()), int(ranks.sum())
    tail = min(obs, total - obs)
    counts = [1] + [0] * tail
    for rank in map(int, ranks):
        for i in range(tail, rank - 1, -1):
            counts[i] += counts[i-rank]
    return min(1.0, 2 * sum(counts) / 2 ** len(d))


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
