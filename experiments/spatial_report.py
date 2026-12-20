"""Cross-check additional comparisons and export aggregate-only reproducibility tables."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from experiments.spatial_eval import TESTS
from experiments.spatial_metrics import METRICS
from experiments.spatial_stats import read, check_table, SCORES
from experiments.spatial_strength import NAMES, REFERENCES
from experiments.spatial_train import ARMS, SEEDS


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def compare(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)


def report(r, out):
    full = read(r/"full/statistics.json")
    component = read(r/"component/statistics.json")
    ext = read(r/"external/external.json")
    strength = read(r/"strength/statistics.json")
    manifest = read(r/"manifest.json")["splits"]
    if any(obj["seeds"] != list(SEEDS) for obj in (full, component, strength)):
        raise ValueError("Incorrect seed order")
    if ext["data_sha256"] != read(r/"full/protocol.json")["data_sha256"] or len(ext["models"]) != 3:
        raise ValueError("External comparison mismatch")
    rows, timing, interventions = [], [], []
    for sp in TESTS:
        if any(n != len(manifest[sp]["names"]) for n in full["routing"][sp]["n"]):
            raise ValueError("Invalid boundary sample count")
        for i, seed in enumerate(SEEDS):
            for arm in (*ARMS, "rapm_only"):
                table = component["splits"][sp] if arm == "rapm_only" else full["splits"][sp]
                rec = {k: (table[k]["rapm_only"] if arm == "rapm_only" else table[k]["arms"][arm])
                       for k in SCORES}
                rows.append(dict(split=sp, model=arm, seed=seed, n=manifest[sp]["count"],
                                 **{k: x["values"][i] for k, x in rec.items()}))
        for name, model in ext["models"].items():
            row = check_table(r/"external"/name/f"{sp}_model.csv", manifest[sp]["names"],
                              model["scores"][sp], SCORES)
            rows.append(dict(split=sp, model=name, seed="external", **row))
    primary = full["splits"]["NC4K"]["S_alpha"]["local_minus"]["mean"]
    compare(wilcoxon(primary["values"], method="exact").pvalue, primary["wilcoxon_p"])
    for i, seed in enumerate(SEEDS):
        folder = r/"strength"/f"seed_{seed}"
        info = read(folder/"scores.json")
        if (info["seed"] != seed or info["sha256"] != read(r/"full"/f"seed_{seed}"/"local/train.json")["sha256"]
                or max(info["max_drift"].values()) > 1e-5):
            raise ValueError("Different strength reference")
        with (folder/"amount.csv").open() as f:
            data = list(csv.DictReader(f))
        if [x["name"] for x in data] != manifest["NC4K"]["names"]:
            raise ValueError("Different amount order")
        amounts = {m: np.array([float(x[m]) for x in data]) for m in NAMES}
        for a, b in (("reduced", "no_u"), ("matched_texture_off", "intact")):
            if np.max(abs(amounts[a]-amounts[b])) > 2e-6:
                raise ValueError("Unmatched intervention")
        for name in NAMES:
            rec = info["scores"][name]
            obs = check_table(folder/f"NC4K_{name}.csv", manifest["NC4K"]["names"], rec, METRICS)
            compare(amounts[name].mean(), strength["amounts"][name]["values"][i])
            for k in METRICS:
                compare(obs[k], strength["metrics"][k]["modes"][name]["values"][i])
            interventions.append(dict(seed=seed, mode=name, insertion=amounts[name].mean(), **obs))
        for mode, metrics in full["interventions"].items():
            if mode in REFERENCES.values():
                continue
            interventions.append(dict(seed=seed, mode=mode, insertion="", n=manifest["NC4K"]["count"],
                                      **{k: metrics[k]["score"]["values"][i] for k in METRICS}))
    hashes = {k: v["sha256"] for k, v in ext["models"].items()}
    hashes.update({a: read(r/"full"/"seed_10"/a/"train.json")["sha256"] for a in ARMS})
    for num in (124, 125):
        log = read(r/f"latency_{num}.json")
        if (log["checkpoints"] != hashes or log["external_sources"] != ext["sources"]
                or log["order_seed"] != num or set(log["sizes"]) != {"224", "352"}):
            raise ValueError("Incompatible latency run")
        for size, obj in log["sizes"].items():
            if set(obj["models"]) != set(hashes) or len(obj["schedule"]) != 6:
                raise ValueError("Missing timing observations")
            for name, model in obj["models"].items():
                if sorted(row.index(name) for row in obj["schedule"]) != list(range(6)):
                    raise ValueError("Unbalanced order")
                x = np.asarray(model["samples_ms"])
                if x.shape != (6, 40) or not np.isfinite(x).all() or x.min() <= 0:
                    raise ValueError("Missing timing samples")
                compare([np.median(x), np.percentile(x, 95)], [model["median_ms"], model["p95_ms"]])
                timing.append(dict(order_seed=num, model=name, size=size, n=x.size, **{
                    k: model[k] for k in ("params", "conv_linear_gflops", "median_ms", "p95_ms")}))
    out.mkdir(parents=True, exist_ok=True)
    write(out/"scores.csv", rows)
    write(out/"interventions.csv", interventions)
    write(out/"latency.csv", timing)
    print("Score rows", len(rows), "intervention rows", len(interventions),
          "timing samples", sum(z["n"] for z in timing), "primary p", primary["wilcoxon_p"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report(a.root, a.out)
