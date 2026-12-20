"""Verify full-network runs and paired measurements before making contrasts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.paired_stats import contrast, summary
from experiments.scale_train import file_hash, save_json
from experiments.spatial_eval import ABLATIONS, TESTS
from experiments.spatial_metrics import METRICS
from experiments.spatial_train import ARMS, ROOT, SEEDS, order
from tools.multi_seed import wilcoxon_exact

SCORES = (*METRICS, "weighted_F")
BLOCKS = {"sem.encoder", "sem.proj", "texture", "tem", "coarse", "rapm", "git", "ncd", "texture_head"}
ROUTING = ("insertion_band", "insertion_rest")


def read(path):
    return json.loads(path.read_text())


def audit_training(folder, seed, arm, protocol, initial, blocks=BLOCKS):
    rec = read(folder/"train.json")
    opt = protocol["config"]["train"]
    n = protocol["n"]
    steps = math.ceil(n / opt["batch_size"])
    if ((rec["seed"], rec["arm"]) != (seed, arm)
            or rec["initial"] != initial.setdefault(seed, rec["initial"])
            or rec["sha256"] != file_hash(folder/"last.pth")
            or rec["history"] != read(folder/"epochs.json")
            or len(rec["history"]) != opt["epochs"]
            or rec["steps"] != steps*opt["epochs"]):
        raise ValueError(f"Incomplete, unpaired or corrupt run {folder}")
    for key in ("first_grad_l2", "weight_change_l2"):
        if set(rec[key]) != blocks or not all(0 < x < math.inf for x in rec[key].values()):
            raise ValueError(f"Unverified block in {folder}/{key}")
    for i, row in enumerate(rec["history"]):
        ix, flip = order(n, seed, i)
        digest = hashlib.sha256(ix.tobytes()+flip.tobytes()).hexdigest()
        if ((row["epoch"], row["steps"], row["images"], row["shuffle"]) != (i+1, steps*(i+1), n, digest)
                or not np.isfinite([row[k] for k in ("loss", "seg", "grad", "coarse")]).all()):
            raise ValueError(f"Epoch mismatch {folder}, epoch {i+1}")
    return rec


def check_table(path, expected, data, fields):
    if file_hash(path) != data["sha256"]:
        raise ValueError(f"Modified scores in {path}")
    with path.open() as f:
        table = list(csv.DictReader(f))
    if (len(table) != data["n"] or len(set(expected)) != len(expected)
            or [x["name"] for x in table] != expected):
        raise ValueError(f"Unmatched image sequence in {path}")
    row = {"n": len(table)}
    for key in fields:
        values = np.array([float(x[key]) for x in table if x[key] != ""])
        if key in ROUTING:
            if any(bool(x[ROUTING[0]]) != bool(x[ROUTING[1]]) for x in table):
                raise ValueError("Incomplete routing pair")
            row["n_band"] = len(values)
        elif len(values) != len(table):
            raise ValueError(f"Missing values in {path}")
        if (not len(values) or not np.isfinite(values).all() or values.min() < -1e-6
                or values.max() > 1.00004 or not abs(values.mean()-data[key]) < 1e-10):
            raise ValueError(f"Invalid scores in {path}, {key}")
        row[key] = float(values.mean())
    return row


def audit(runs, manifest, seeds):
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("At least two distinct seeds required")
    protocol = read(runs/"protocol.json")
    info = read(manifest)["splits"]
    if (file_hash(manifest) != protocol["data_sha256"] or protocol["n"] != info["Train"]["count"]
            or any(file_hash(ROOT/f) != h for f, h in protocol["code"].items())):
        raise ValueError("Data or training source mismatch")
    rows, training, initial, settings = [], [], {}, set()
    for seed in seeds:
        for arm in ARMS:
            folder = runs/f"seed_{seed}"/arm
            rec = audit_training(folder, seed, arm, protocol, initial)
            training.append(rec)
            for split in TESTS:
                result = read(folder/"eval"/f"{split}.json")
                spec = result["spec"]
                settings.add(tuple(spec[k] for k in ("batch", "torch", "device", "cv2")))
                modes = ["model"]
                if arm == "local" and split == "NC4K":
                    modes.extend(ABLATIONS)
                if ((spec["seed"], spec["arm"], spec["sha256"]) != (seed, arm, rec["sha256"])
                        or set(result["scores"]) != set(modes)):
                    raise ValueError(f"Mismatched evaluation {folder}, {split}")
                for mode in modes:
                    fields = METRICS if mode != "model" else SCORES + (ROUTING if arm == "local" else ())
                    obs = check_table(folder/"eval"/f"{split}_{mode}.csv", info[split]["names"],
                                      result["scores"][mode], fields)
                    rows.append(dict(seed=seed, arm=arm, split=split, mode=mode, **obs))
    if (len(settings) != 1 or len(set(initial.values())) != len(seeds)
            or len({x["parameters"] for x in training}) != 1
            or len({x["sha256"] for x in training}) != len(training)):
        raise ValueError("Unmatched evaluation, capacity or duplicate fit")
    totals = dict(models=len(training), parameters=training[0]["parameters"],
                  steps=sum(x["steps"] for x in training),
                  train_images=sum(y["images"] for x in training for y in x["history"]),
                  scores=sum(x["n"] for x in rows), tables=len(rows))
    return rows, totals


def analyze(rows, seeds):
    index = {(r["seed"], r["split"], r["arm"], r["mode"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate rows")

    def vector(split, metric, arm="local", mode="model"):
        return np.array([index[s, split, arm, mode][metric] for s in seeds])

    result = dict(seeds=list(seeds), splits={}, interventions={}, routing={})
    for sp in TESTS:
        table = result["splits"][sp] = {}
        for k in SCORES:
            v = {a: vector(sp, k, a) for a in ARMS}
            diffs = {a: contrast(v["local"]-x) for a, x in v.items() if a != "local"}
            if (sp, k) == ("NC4K", "S_alpha"):
                diffs["mean"]["wilcoxon_p"] = wilcoxon_exact(v["local"], v["mean"])
            table[k] = dict(arms={a: summary(x) for a, x in v.items()}, local_minus=diffs)
        band, rest = [vector(sp, k) for k in ROUTING]
        result["routing"][sp] = dict(n=vector(sp, "n_band").tolist(), band=summary(band),
                                      rest=summary(rest), band_minus_rest=contrast(band-rest))
    for mode in ABLATIONS:
        table = result["interventions"][mode] = {}
        for k in METRICS:
            x = vector("NC4K", k, mode=mode)
            table[k] = dict(score=summary(x), intact_minus=contrast(vector("NC4K", k)-x))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = p.parse_args()
    rows, totals = audit(args.runs, args.manifest, args.seeds)
    stats = analyze(rows, args.seeds)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"by_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "arm", "split", "mode", "n", *SCORES, "n_band", *ROUTING])
        writer.writeheader()
        writer.writerows(rows)
    save_json(dict(audit=totals, **stats), args.out/"statistics.json")
    print(totals)
    print(stats["splits"]["NC4K"]["S_alpha"]["local_minus"]["mean"])


if __name__ == "__main__":
    main()
