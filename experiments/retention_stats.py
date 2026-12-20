"""Audit every fit and recompute the locked contrasts from per-image records."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from experiments.paired_stats import summary, contrast
from experiments.retention_train import ARMS, ROOT, read, file_hash, save_json, order, split
from experiments.retention_eval import TRACE, INTERVENTIONS, jobs, check_result
from experiments.spatial_eval import TESTS
from experiments.spatial_stats import check_table, SCORES
from experiments.spatial_metrics import METRICS
from tools.multi_seed import wilcoxon_exact


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def write_csv(dest, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def training(runs, protocol, spec, info):
    cfg = protocol["config"]
    study = cfg["study"]
    train, val = split(info["Train"]["names"], study["validation"])
    check(np.array_equal(train, protocol["train"]) and np.array_equal(val, protocol["val"]), "Training IDs")
    check(all(file_hash(ROOT/k) == v for k, v in protocol["code"].items()), "Training code")
    spec_map, records, history, params = {}, {}, [], {}
    initial, common = {}, {}
    n = len(train)
    steps = math.ceil(n/cfg["train"]["batch_size"])
    for seed in study["seeds"]:
        for arm in study["arms"]:
            folder = runs/f"seed_{seed}"/arm
            rec = read(folder/"train.json")
            check((rec["protocol"], rec["seed"], rec["arm"]) == (spec, seed, arm), folder)
            check(len(rec["history"]) == cfg["train"]["epochs"], "Missing epochs")
            check(params.setdefault(arm, rec["parameters"]) == rec["parameters"], "Parameter counts")
            if arm in ("local", "uniform"):
                check(initial.setdefault(seed, rec["initial"]) == rec["initial"], "Initial values")
                check(rec["controller_delta"] > 0, "Controller did not change")
            if arm != "multiply":
                check(common.setdefault(seed, rec["common"]) == rec["common"], "Shared parameter mismatch")
            for key in ("gradients", "delta"):
                blocks = {"sem.encoder", "sem.proj", "texture", "tem", "coarse", "rapm", "git", "ncd", "texture_head"}
                if key == "gradients" and arm in ("local", "uniform"):
                    blocks.add("controller")
                check(set(rec[key]) == blocks and all(0 < x < math.inf for x in rec[key].values()), key)
            for j, row in enumerate(rec["history"]):
                perm, f = order(n, seed, j)
                expected = hashlib.sha256(train[perm].tobytes()+f.tobytes()).hexdigest()
                check((row["epoch"], row["images"], row["steps"], row["shuffle"]) ==
                      (j+1, n, steps*(j+1), expected), "Batch sequence")
                check(np.isfinite([row["loss"], row["val_mae"]]).all(), "Invalid training history")
                history.append(dict(seed=seed, arm=arm, **{k: row[k] for k in
                                    ("epoch", "steps", "images", "loss", "seg", "gradient", "coarse", "val_mae")}))
            for epoch in study["checkpoints"]:
                ck = f"epoch_{epoch:02d}.pth"
                h = file_hash(folder/ck)
                check(h == rec["checkpoints"][ck], folder/ck)
                spec_map[seed, arm, epoch] = h
            records[seed, arm] = rec
    check(len(set(initial.values())) == len(study["seeds"]), "Repeated initial state")
    check(len(set(spec_map.values())) == len(spec_map), "Duplicate checkpoint")
    check(params["local"] == params["uniform"] == params["matched"]+4 == params["fixed"]+4, "Budget mismatch")
    totals = dict(models=len(records), checkpoints=len(spec_map), epochs=len(history),
                  train_images=n*len(history), steps=steps*len(history), parameters=params,
                  training_size=n, development_size=len(val))
    return spec_map, history, totals


def trace_rows(path, obs, names, identifiers):
    with np.load(path, allow_pickle=False) as data:
        check(list(data["names"]) == names and tuple(data["columns"]) == TRACE, path)
        x = data["data"].astype(float)
    check(x.shape == (len(names), 3, len(TRACE)) and np.isfinite(x).all(), path)
    np.testing.assert_allclose(x.mean((0, 1)), [obs["mean"][k] for k in TRACE], atol=1e-8)
    np.testing.assert_allclose(x.max((0, 1)), [obs["maxima"][k] for k in TRACE], atol=1e-8)
    for j in range(3):
        table = dict(identifiers, stage=j+1)
        for col, k in enumerate(TRACE):
            z = x[:, j, col]
            table[k] = float(z.mean())
            if k.endswith("_error"):
                table["max_"+k] = float(z.max())
        table["min_A"] = float(x[:, j, TRACE.index("min_A")].min())
        table["max_A"] = float(x[:, j, TRACE.index("max_A")].max())
        table["within_tolerance"] = (table["min_A"] >= -1e-6 and table["max_A"] <= 1+1e-6 and
                                     max(table["max_"+k] for k in ("A_error", "gain_error", "mass_error")) < 1e-4)
        yield table


def evaluate(root, protocol, spec, ckpts, info):
    rows, traces, environments = [], [], set()
    for seed, arm, epoch, splits in jobs(protocol["config"]):
        dest = root/f"seed_{seed}"/arm/f"epoch_{epoch:02d}"
        for sp in splits:
            file = dest/f"{sp}.json"
            result = read(file)
            desc = result["spec"]
            check((desc["seed"], desc["arm"], desc["epoch"], desc["protocol"], desc["sha256"]) ==
                  (seed, arm, epoch, spec, ckpts[seed, arm, epoch]), file)
            check(all(file_hash(ROOT/k) == v for k, v in desc["source"].items()), "Evaluation code")
            environments.add(tuple(desc[k] for k in ("torch", "cv2", "batch", "device")))
            check_result(dest, sp, result, desc)
            modes = ["model"]
            if sp == "NC4K" and arm == "local":
                modes.extend(INTERVENTIONS)
            check(set(result["scores"]) == set(modes), file)
            check(set(result["moments"]) == (set(modes) if arm in ("local", "uniform", "fixed") else set()), file)
            for mode in modes:
                index = dict(seed=seed, arm=arm, epoch=epoch, split=sp, mode=mode)
                path = dest/f"{sp}_{mode}.csv"
                obs = check_table(path, info[sp]["names"], result["scores"][mode],
                                  SCORES if mode == "model" else METRICS)
                rows.append(dict(index, **obs))
                if mode in result["moments"]:
                    traces.extend(trace_rows(dest/f"{sp}_{mode}_moments.npz",
                                             result["moments"][mode], info[sp]["names"], index))
    check(len(environments) == 1, "Changing evaluation environment")
    return rows, traces


def analyze(rows, cfg):
    seeds = cfg["study"]["seeds"]
    last = cfg["train"]["epochs"]
    index = {(row["seed"], row["arm"], row["epoch"], row["split"], row["mode"]): row for row in rows}
    check(len(index) == len(rows) and len(seeds) >= 2, "Unpaired runs")
    result = dict(seeds=seeds, milestones={})
    for e in cfg["study"]["checkpoints"]:
        epoch = result["milestones"][str(e)] = {}
        for sp in TESTS if e == last else ("NC4K",):
            table = epoch[sp] = {}
            for k in SCORES:
                v = {a: np.array([index[s, a, e, sp, "model"][k] for s in seeds]) for a in ARMS}
                diffs = {a: contrast(v["local"]-v[a]) for a in ARMS if a != "local"}
                if sp == "NC4K" and e == last and k == "S_alpha":
                    diffs["uniform"]["wilcoxon_p"] = wilcoxon_exact(v["local"], v["uniform"])
                rec = table[k] = dict(arms={a: summary(x) for a, x in v.items()}, local_minus=diffs)
                if sp == "NC4K" and k in METRICS:
                    rec["interventions"] = {}
                    for m in INTERVENTIONS:
                        x = np.array([index[s, "local", e, sp, m][k] for s in seeds])
                        rec["interventions"][m] = dict(score=summary(x), changed_minus_intact=contrast(x-v["local"]))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "eval", "manifest", "out"):
        ap.add_argument("--"+k, type=Path, required=True)
    args = ap.parse_args()
    path = args.runs/"protocol.json"
    protocol, spec = read(path), file_hash(path)
    check(file_hash(args.manifest) == protocol["data_sha256"], "Manifest mismatch")
    info = read(args.manifest)["splits"]
    check(all(v["side"] == protocol["config"]["data"]["size"] for v in info.values()), "Resolution mismatch")
    hashes, history, totals = training(args.runs, protocol, spec, info)
    rows, traces = evaluate(args.eval, protocol, spec, hashes, info)
    result = analyze(rows, protocol["config"])
    constrained = [t for t in traces if t["mode"] != "unprojected"]
    result["audit"] = dict(totals, score_files=len(rows), scored_images=sum(r["n"] for r in rows),
                           constrained_stage_tables=len(constrained),
                           failed_tables=sum(not t["within_tolerance"] for t in constrained),
                           maxima={k: max(t["max_"+k] for t in constrained)
                                   for k in ("A_error", "gain_error", "mass_error")})
    args.out.mkdir(exist_ok=True, parents=True)
    for key, obs in (("scores", rows), ("training", history), ("moments", traces)):
        write_csv(args.out/f"{key}.csv", obs)
    save_json(result, args.out/"statistics.json")
    print(result["audit"])
    last = str(protocol["config"]["train"]["epochs"])
    print(result["milestones"][last]["NC4K"]["S_alpha"]["local_minus"]["uniform"])


if __name__ == "__main__":
    main()
