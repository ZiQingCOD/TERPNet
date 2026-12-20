"""Paired head diagnostics. Images are averaged within seed before comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from experiments.paired_heads import ARMS, SPLITS
from tools.multi_seed import wilcoxon_exact

PRIMARY = ("rapm_only", "gate", "contiguous")


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        np.array(values)[order] * np.arange(len(values), 0, -1)))
    return adjusted.tolist()


def summary(x):
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), values=x.tolist())


def contrast(diff):
    half = t.ppf(0.975, len(diff)-1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return dict(**summary(diff), positive=int((diff > 0).sum()),
                ci95=[float(diff.mean()-half), float(diff.mean()+half)])


def load_rows(folder, seeds):
    if len(seeds) < 2 or len(seeds) != len(set(seeds)):
        raise ValueError("At least two distinct seeds required")
    protocol = json.loads((folder / "protocol.json").read_text())
    names = {}
    params = {}
    rows = []
    for seed in seeds:
        for arm in ARMS:
            run = folder / f"seed_{seed}" / arm
            doc = json.loads((run / "metrics.json").read_text())
            if (doc["seed"], doc["arm"]) != (seed, arm) or len(doc["losses"]) != protocol["epochs"]:
                raise ValueError(f"Run identifier or epoch mismatch in {run}")
            if params.setdefault(arm, doc["params"]) != doc["params"]:
                raise ValueError(f"Parameter change in {run}")
            for sp in SPLITS:
                m = doc["scores"][sp]
                with (run / f"{sp}.csv").open() as f:
                    images = list(csv.DictReader(f))
                ids = [x["name"] for x in images]
                expected = protocol["features"]["splits"][sp]["count"]
                if (m["n"] != expected or len(ids) != expected or len(set(ids)) != expected
                        or names.setdefault(sp, ids) != ids):
                    raise ValueError(f"Image count or alignment mismatch in {run}")
                for k in ("S_alpha", "MAE"):
                    v = np.array([float(r[k]) for r in images])
                    if (not np.isfinite(v).all() or v.min() < 0 or v.max() > 1.000001
                            or abs(v.mean() - m[k]) > 1e-10):
                        raise ValueError(f"Invalid {k} in {run}")
                rows.append(dict(seed=seed, arm=arm, params=doc["params"], split=sp, **m))
    if len({params[k] for k in ("full", "gate", "contiguous")}) != 1:
        raise ValueError("Unmatched operator parameter counts")
    return rows


def analyze(rows, seeds):
    output = {"seeds": seeds, "splits": {}}
    for sp in SPLITS:
        block = output["splits"][sp] = {}
        for metric in ("S_alpha", "MAE"):
            vec = {k: np.array([r[metric] for r in rows if r["split"] == sp and r["arm"] == k])
                   for k in ARMS}
            if any(len(x) != len(seeds) for x in vec.values()):
                raise ValueError("Unpaired observations")
            diff = {k: contrast(vec["full"] - vec[k]) for k in ARMS if k != "full"}
            if sp == "COD10K" and metric == "S_alpha":
                p = [wilcoxon_exact(vec["full"], vec[k]) for k in PRIMARY]
                for k, raw, adj in zip(PRIMARY, p, holm(p)):
                    diff[k].update(wilcoxon_p=raw, holm_p=adj)
            interaction = vec["full"] - vec["tem_rapm"] - vec["rapm_git"] + vec["rapm_only"]
            block[metric] = dict(arms={k: summary(v) for k, v in vec.items()},
                                 full_minus=diff, tem_by_git=contrast(interaction))
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(8)))
    args = ap.parse_args()
    rows = load_rows(args.runs, args.seeds)
    stats = analyze(rows, args.seeds)
    with (args.runs / "by_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.runs / "statistics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    for k in PRIMARY:
        row = stats["splits"]["COD10K"]["S_alpha"]["full_minus"][k]
        lo, hi = row["ci95"]
        print(f"full - {k}: {row['mean']:+.5f}  CI [{lo:+.5f}, {hi:+.5f}]  Holm p={row['holm_p']:.5f}")


if __name__ == "__main__":
    main()
