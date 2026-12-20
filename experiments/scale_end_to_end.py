"""Aggregate queue results separately from the frozen-feature experiment."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.queue import SCALE, SPLITS
from experiments.scale_stats import PRIMARY
from experiments.scale_train import save_json
from experiments.paired_stats import summary, contrast, holm
from tools.multi_seed import wilcoxon_exact

NAMES = {"adaptive": "adaptive", "fixed": "fixed", "insert": "insert_aux", "multiply": "gate_aux"}
METRICS = ("S_alpha", "MAE", "E_phi", "F_beta_w")


def collect(root, seeds):
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Supply distinct paired seeds")
    reference, results, counts = None, {}, {}
    for arm, key in NAMES.items():
        rows = results[arm] = []
        for seed in seeds:
            name = f"scale_{key}_s{seed}"
            cfg = json.loads((root / "runs" / name / "config.json").read_text())
            if (cfg["model"].pop("rapm_mode") != SCALE[key] or cfg["train"]["coarse_weight"] != 0.5
                    or not cfg["train"].get("paired_init")):
                raise ValueError(f"Unexpected training configuration for {name}")
            if reference is None:
                reference = cfg
            if reference != cfg:
                raise ValueError(f"Inconsistent settings for {name}")
            row = json.loads((root / "results" / f"{name}.json").read_text())
            for sp in SPLITS:
                n = row[sp]["n"]
                if n <= 0 or n != counts.setdefault(sp, n):
                    raise ValueError(f"Unequal test counts for {name}")
                if not all(np.isfinite(row[sp][m]) for m in METRICS):
                    raise ValueError(f"Missing metrics for {name}")
            rows.append(row)
    report = dict(seeds=seeds, n=counts, splits={})
    for sp in SPLITS:
        block = report["splits"][sp] = {}
        for metric in METRICS:
            v = {k: np.array([r[sp][metric] for r in rows]) for k, rows in results.items()}
            cs = {k: contrast(v["adaptive"] - v[k]) for k in PRIMARY}
            if (sp, metric) == ("NC4K", "S_alpha"):
                raw = [wilcoxon_exact(v["adaptive"], v[k]) for k in PRIMARY]
                for k, p, q in zip(PRIMARY, raw, holm(raw)):
                    cs[k].update(wilcoxon_p=p, holm_p=q)
            block[metric] = dict(arms={k: summary(x) for k, x in v.items()}, paired=cs)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    args = parser.parse_args()
    out = collect(args.root, args.seeds)
    save_json(out, args.root / "scale_end_to_end.json")
