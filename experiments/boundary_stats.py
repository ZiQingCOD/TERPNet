"""Verify identity and training parity, then estimate paired macro boundary F."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from experiments.boundary_eval import (SCORES, SENSITIVITY, DIAGNOSTICS, INTERVENTIONS,
                                       check_result, jobs, TESTS)
from experiments.boundary_train import ARMS, REFINED, ROOT, read, file_hash, save_json, order, split
from experiments.retention_stats import check, write_csv
from experiments.spatial_stats import check_table, BLOCKS
from experiments.paired_stats import summary, contrast
from tools.multi_seed import wilcoxon_exact


def training(runs, protocol, spec, info):
    cfg = protocol["config"]
    study = cfg["study"]
    train, val = split(info["Train"]["names"], study["validation"])
    check(np.array_equal(train, protocol["train"]) and np.array_equal(val, protocol["val"]), "Training IDs")
    check(all(file_hash(ROOT/k) == v for k, v in protocol["code"].items()), "Training code")
    ckpts, history, params, seen = {}, [], {}, set()
    n = len(train)
    steps = math.ceil(n/cfg["train"]["batch_size"])
    for seed in study["seeds"]:
        shared = {}
        for arm in study["arms"]:
            folder = runs/f"seed_{seed}"/arm
            rec = read(folder/"train.json")
            check((rec["protocol"], rec["seed"], rec["arm"]) == (spec, seed, arm), folder)
            check(len(rec["history"]) == cfg["train"]["epochs"], "Epoch count")
            check(params.setdefault(arm, rec["parameters"]) == rec["parameters"], "Unstable parameter count")
            check(rec["controller_delta"] > 0, "Unchanged retention controller")
            blocks = set(BLOCKS)
            keys = ["common"]
            if arm != "prior":
                blocks.update(("detail", "edge"))
                keys.append("partial")
            if arm in REFINED:
                blocks.update(("signed", "amplitude"))
                keys.append("initial")
            for key in keys:
                check(shared.setdefault(key, rec[key]) == rec[key], f"Unpaired {key} parameters")
            for key in ("gradients", "delta"):
                expected = blocks | ({"controller"} if key == "gradients" else set())
                check(set(rec[key]) == expected and all(0 < x < math.inf for x in rec[key].values()), key)
            for j, row in enumerate(rec["history"]):
                perm, flip = order(n, seed, j)
                digest = hashlib.sha256(train[perm].tobytes()+flip.tobytes()).hexdigest()
                check((row["epoch"], row["images"], row["steps"], row["shuffle"]) ==
                      (j+1, n, steps*(j+1), digest), "Batch order")
                check((row["edge"] > 0) == (arm not in ("prior", "unsupervised")), "Incorrect supervision")
                fields = ("epoch", "steps", "images", "loss", "seg", "gradient", "coarse", "edge", "val_mae")
                check(np.isfinite([row[k] for k in fields]).all(), "Invalid training record")
                history.append(dict(seed=seed, arm=arm, **{k: row[k] for k in fields}))
            for epoch in study["checkpoints"]:
                key = f"epoch_{epoch:02d}.pth"
                h = file_hash(folder/key)
                check(rec["checkpoints"][key] == h, folder/key)
                ckpts[seed, arm, epoch] = h
        check(shared["initial"] not in seen, "Repeated initialization")
        seen.add(shared["initial"])
    check(len(set(ckpts.values())) == len(ckpts), "Repeated weights")
    check(len(set(params[a] for a in REFINED)) == 1, "Capacity mismatch")
    return ckpts, history, dict(models=len(seen)*len(ARMS), epochs=len(history), steps=steps*len(history),
                                checkpoints=len(ckpts), parameters=params, training_size=n, dev_size=len(val))


def inspect_diag(file, names, report):
    with file.open() as f:
        rows = list(csv.DictReader(f))
    check([v["name"] for v in rows] == names and report["n"] == len(names), "Diagnostic IDs")
    record = {}
    for k in DIAGNOSTICS:
        x = np.array([float(v[k]) for v in rows])
        check(np.isfinite(x).all() and x.min() >= -1e-6 and abs(x.mean()-report[k]) < 1e-8, k)
        record[k] = float(x.mean())
        if k.endswith("_error"):
            record["maximum_"+k] = float(x.max())
        if k == "shift_fallback":
            record["fallback_count"] = int(x.sum())
    return record


def evaluate(root, cfg, spec, hashes, info):
    rows, diag, env = [], [], set()
    for seed, arm, epoch, splits in jobs(cfg):
        folder = root/f"seed_{seed}"/arm/f"epoch_{epoch:02d}"
        for sp in splits:
            rec = read(folder/f"{sp}.json")
            desc = rec["spec"]
            check((desc["seed"], desc["arm"], desc["epoch"], desc["protocol"], desc["sha256"]) ==
                  (seed, arm, epoch, spec, hashes[seed, arm, epoch]), folder)
            check(all(file_hash(ROOT/k)==h for k,h in desc["source"].items()), "Evaluation code")
            env.add(tuple(desc[k] for k in ("torch", "cv2", "batch", "device")))
            check_result(folder, sp, rec, desc)
            labels = {"model"}
            if arm == "boundary" and epoch == cfg["train"]["epochs"]:
                labels.update((*INTERVENTIONS, "diagnostics"))
            check(set(rec["scores"]) == labels, "Incorrect intervention list")
            for k,v in rec["scores"].items():
                file = folder/f"{sp}_{k}.csv"
                names = info[sp]["names"]
                if k == "diagnostics":
                    diag.append(dict(seed=seed, split=sp, n=len(names), **inspect_diag(file, names, v)))
                else:
                    values = check_table(file, names, v, SCORES if k=="model" else SENSITIVITY)
                    rows.append(dict(seed=seed, arm=arm, epoch=epoch, split=sp, mode=k, **values))
    check(len(env)==1, "Inconsistent evaluation environment")
    return rows, diag


def analyze(rows, cfg):
    seeds, last = cfg["study"]["seeds"], cfg["train"]["epochs"]
    idx = {(r["seed"], r["arm"], r["epoch"], r["split"], r["mode"]):r for r in rows}
    check(len(idx)==len(rows) and len(seeds)>=2, "Duplicate or missing observations")
    result = dict(seeds=seeds, milestones={})
    for e in cfg["study"]["checkpoints"]:
        table = result["milestones"][str(e)] = {}
        for sp in (*TESTS, "Macro") if e==last else ("NC4K",):
            cols = table[sp] = {}
            splits = TESTS if sp == "Macro" else [sp]
            for k in SCORES:
                def values(a, m="model"):
                    return np.array([np.mean([idx[s,a,e,d,m][k] for d in splits]) for s in seeds])
                base = values("boundary")
                scores = {a:summary(values(a)) for a in ARMS}
                changes = {a:contrast(base-values(a)) for a in ARMS if a!="boundary"}
                if e == last and sp == "Macro" and k == "boundary_F":
                    changes["uniform"]["wilcoxon_p"] = wilcoxon_exact(base,values("uniform"))
                data = cols[k] = dict(arms=scores, boundary_minus=changes)
                if e==last and k in SENSITIVITY:
                    data["interventions"] = {m:contrast(values("boundary",m)-base) for m in INTERVENTIONS}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("runs","eval","manifest","out"):
        p.add_argument("--"+k, required=True, type=Path)
    a = p.parse_args()
    proto = a.runs/"protocol.json"
    protocol, spec = read(proto), file_hash(proto)
    cfg = protocol["config"]
    check(file_hash(a.manifest)==protocol["data_sha256"], "Manifest")
    info = read(a.manifest)["splits"]
    check(all(v["side"]==cfg["data"]["size"] for v in info.values()), "Grid mismatch")
    ckpts, history, totals = training(a.runs, protocol, spec, info)
    rows, diag = evaluate(a.eval, cfg, spec, ckpts, info)
    result = analyze(rows,cfg)
    maxima = {k:max(d["maximum_"+k+"_error"] for d in diag) for k in ("uniform","shift")}
    totals.update(score_files=len(rows), scored_images=sum(v["n"] for v in rows),
                  diagnostic_images=sum(v["n"] for v in diag), maximum_errors=maxima,
                  fallback_count=sum(v["fallback_count"] for v in diag), tolerance_met=max(maxima.values())<1e-5)
    result["audit"] = totals
    a.out.mkdir(exist_ok=True, parents=True)
    for key,data in (("training",history),("diagnostics",diag),("scores",rows)):
        write_csv(a.out/(key+".csv"),data)
    save_json(result, a.out/"statistics.json")
    print(totals)
    print(result["milestones"][str(cfg["train"]["epochs"])]["Macro"]["boundary_F"]["boundary_minus"]["uniform"])


if __name__=="__main__":
    main()
