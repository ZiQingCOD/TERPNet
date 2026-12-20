"""Compare retrained full insertion and local models with a separate RAPM-only configuration."""
import argparse
from copy import deepcopy
import csv
from pathlib import Path

import numpy as np

from experiments.paired_stats import contrast, summary
from experiments.scale_train import file_hash, save_json
from experiments.spatial_eval import TESTS
from experiments.spatial_stats import (BLOCKS, SCORES, analyze, audit, audit_training,
                                       check_table, read)
from experiments.spatial_train import SEEDS


def component_runs(folder, protocol, manifest, seeds):
    actual = read(folder/"protocol.json")
    expected = deepcopy(protocol)
    expected["config"]["model"].update(use_tem=False, use_git=False, rapm_mode="insert")
    if expected != actual or file_hash(manifest) != actual["data_sha256"]:
        raise ValueError("The component run must differ only in the specified architecture")
    blocks = (BLOCKS - {"tem", "git"}) | {"plain"}
    info = read(manifest)["splits"]
    rows, params, initial, hashes = [], set(), {}, set()
    for seed in seeds:
        dest = folder/f"seed_{seed}"/"insert"
        rec = audit_training(dest, seed, "insert", actual, initial, blocks)
        params.add(rec["parameters"])
        hashes.add(rec["sha256"])
        for split in TESTS:
            doc = read(dest/"eval"/f"{split}.json")
            spec = doc["spec"]
            if ((spec["seed"], spec["arm"], spec["sha256"]) != (seed, "insert", rec["sha256"])
                    or set(doc["scores"]) != {"model"}):
                raise ValueError("Model or evaluation mismatch")
            scores = check_table(dest/"eval"/f"{split}_model.csv", info[split]["names"],
                                 doc["scores"]["model"], SCORES)
            rows.append(dict(seed=seed, split=split, **scores))
    if len(params) != 1 or len(hashes) != len(seeds) or len(set(initial.values())) != len(seeds):
        raise ValueError("Unmatched parameter count or duplicate run")
    return rows, params.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "component", "manifest"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    full, totals = audit(a.runs, a.manifest, SEEDS)
    primary = analyze(full, SEEDS)
    rows, params = component_runs(a.component, read(a.runs/"protocol.json"), a.manifest, SEEDS)
    result = dict(seeds=SEEDS, params=params, full_params=totals["parameters"], splits={})
    for sp in TESTS:
        table = result["splits"][sp] = {}
        for metric in SCORES:
            v = np.array([row[metric] for row in rows if row["split"] == sp])
            control = primary["splits"][sp][metric]["arms"]
            diffs = {arm: contrast(np.array(control[arm]["values"])-v) for arm in control}
            table[metric] = dict(rapm_only=summary(v), full_minus_rapm=diffs)
    with (a.component/"by_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_json(result, a.component/"statistics.json")
    print(result["splits"]["COD10K"]["S_alpha"])


if __name__ == "__main__":
    main()
