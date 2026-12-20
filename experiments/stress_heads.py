"""Exploratory COD10K coarse-logit interventions on already fitted heads."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.paired_heads import Probe, read_split, score
from experiments.paired_stats import contrast, summary
from terpnet.deploy import fold_response
from tools.synthetic_probe import patch_coarse

MODES = ("flat", "shift", "invert")
ARMS = ("full", "gate", "contiguous")


@torch.inference_mode()
def evaluate_run(run, data, arm, seed, args):
    saved = json.loads((run / "metrics.json").read_text())
    if (saved["arm"], saved["seed"]) != (arm, seed):
        raise ValueError(f"Run mismatch in {run}")
    out = run / "stress"
    out.mkdir(exist_ok=True)
    net = Probe(arm)
    net.load_state_dict(torch.load(run / "weights.pt", map_location="cpu", weights_only=True))
    net.to(args.device).eval()
    result = dict(clean=saved["scores"]["COD10K"])
    for condition in MODES:
        patch_coarse(net, condition)
        result[condition] = score(net, data, args, out / f"{condition}.csv")
    if arm == "full":
        patch_coarse(net, "clean")
        x = [z[:args.batch].to(args.device, dtype=torch.float32) for z in data[0][:-1]]
        reference = net(x, 224)["logits"]
        for stage in net.rapm.stages:
            stage.gsc = fold_response(stage.gsc)
        folded = net(x, 224)["logits"]
        torch.testing.assert_close(folded, reference, rtol=1e-4, atol=1e-5)
        result["fold_max_abs_logit"] = float((reference - folded).abs().max())
    (out / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def check_scores(run, result, expected):
    """Verify that every intervention covers the identical clean test list."""
    with (run / "COD10K.csv").open() as f:
        ids = [row["name"] for row in csv.DictReader(f)]
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(f"Bad clean split in {run}")
    doc = json.loads((run / "metrics.json").read_text())
    if result["clean"] != doc["scores"]["COD10K"]:
        raise ValueError(f"Stale clean scores in {run}")
    for mode in MODES:
        with (run / "stress" / f"{mode}.csv").open() as f:
            rows = list(csv.DictReader(f))
        if ids != [r["name"] for r in rows] or result[mode]["n"] != expected:
            raise ValueError(f"Misaligned {mode} split in {run}")
        for metric in ("S_alpha", "MAE"):
            values = np.array([float(r[metric]) for r in rows])
            if not np.isclose(result[mode][metric], values.mean(), rtol=0, atol=1e-10):
                raise ValueError(f"Invalid {mode} scores in {run}")


def summarize(runs):
    stats = {}
    for metric in ("S_alpha", "MAE"):
        block = stats[metric] = {}
        cols = {}
        for arm in ARMS:
            values = runs[arm]
            scores = {c: np.array([row[c][metric] for row in values])
                      for c in ("clean", *MODES)}
            cols[arm] = {c: scores[c] - scores["clean"] for c in MODES}
            block[arm] = {c: summary(x) for c, x in scores.items()}
        # Within each seed, compare the *changes* from the clean score.
        for arm in ARMS[1:]:
            block[f"change_full_minus_{arm}"] = {
                c: contrast(cols["full"][c] - cols[arm][c]) for c in MODES}
    stats["fold_max_abs_logits"] = [r["fold_max_abs_logit"] for r in runs["full"]]
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((args.runs / "protocol.json").read_text())
    info = json.loads((args.cache / "manifest.json").read_text())
    if info != protocol["features"] or protocol["device"] != args.device:
        raise ValueError("Cache or device mismatch")
    args.batch = protocol["batch"]
    data = None
    runs = {arm: [] for arm in ARMS}
    for seed in args.seeds:
        for arm in ARMS:
            run = args.runs / f"seed_{seed}" / arm
            f = run / "stress/scores.json"
            if not f.exists():
                if args.summarize:
                    raise FileNotFoundError(f)
                if data is None:
                    data = read_split(args.cache, "COD10K", info["splits"]["COD10K"])
                evaluate_run(run, data, arm, seed, args)
                print("scored", seed, arm, flush=True)
            result = json.loads(f.read_text())
            if args.summarize:
                check_scores(run, result, info["splits"]["COD10K"]["count"])
            runs[arm].append(result)
    if args.summarize:
        if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
            ap.error("Specify at least two distinct seed IDs")
        result = dict(seeds=args.seeds, **summarize(runs))
        (args.runs / "stress.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
