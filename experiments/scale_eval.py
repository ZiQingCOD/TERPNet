"""Evaluate matched trained heads and fixed-weight routing interventions."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.paired_heads import Probe, read_split
from experiments.scale_train import file_hash, MODES, TESTS, save_json
from terpnet.metrics import smeasure, emeasure
from terpnet.scale import route_weight

INTERVENTIONS = {"clamped": "scale_fixed", "inverted": "scale_inverse"}
BASELINES = ("full", "rapm_only")
ARMS = (*MODES, *INTERVENTIONS, *BASELINES)
METRICS = ("S_alpha", "MAE", "E_adaptive")


def model_spec(arm):
    if arm in BASELINES:
        return arm, arm, "insert"
    if arm in INTERVENTIONS:
        return "adaptive", "full", INTERVENTIONS[arm]
    return arm, "full", MODES[arm]


def check_prior(protocol, old):
    a, b = protocol["cache"], old["features"]
    if any(a[k] != b[k] for k in ("weights", "size", "exclusions", "torch", "torchvision", "device")):
        raise ValueError("Prior data or backbone settings differ")
    if a["splits"]["Train"] != b["splits"]["Train"]:
        raise ValueError("Prior training data differ")
    if any(protocol[k] != old[k] for k in ("epochs", "batch", "lr", "device", "torch")):
        raise ValueError("Prior training protocol differs")


@torch.inference_mode()
def evaluate(model, dataset, path, device):
    data, names = dataset
    rows = []
    for i in range(0, len(names), 32):
        sl = slice(i, i + 32)
        x = [z[sl].to(device=device, dtype=torch.float32) for z in data[:-1]]
        out = model(x, 224)
        prob = out["logits"].sigmoid()[:, 0].cpu().numpy()
        gt = data[-1][sl, 0].numpy()
        reverse = 1 - out["coarse"].sigmoid()
        proxy = (1 - reverse).mean((1, 2, 3)).cpu().numpy()
        # Always log the natural weight implied by the proxy, even for a fixed intervention.
        natural = route_weight(reverse).flatten().cpu().numpy()
        for p, g, name, a, w in zip(prob, gt, names[sl], proxy, natural):
            rows.append((name, smeasure(p, g), float(np.abs(p - g).mean(dtype=np.float64)),
                         emeasure(p, g), g.mean(), float(a), float(w)))
    values = np.array([r[1:] for r in rows])
    if not np.isfinite(values).all() or len(rows) != len(names):
        raise ValueError("Missing or invalid score")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", *METRICS, "foreground", "proxy", "natural_gate"])
        writer.writerows(rows)
    tmp.replace(path)
    return dict(n=len(names), sha256=file_hash(path),
                **dict(zip(METRICS, values.mean(0)[:len(METRICS)].tolist())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "cache", "prior"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(8)))
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--wait-seconds", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(2)
    protocol = json.loads((args.runs / "protocol.json").read_text())
    meta = json.loads((args.cache / "manifest.json").read_text())
    if meta != protocol["cache"]:
        raise ValueError("Mismatched evaluation cache")
    if set(BASELINES).intersection(args.arms):
        check_prior(protocol, json.loads((args.prior / "protocol.json").read_text()))
    sets = {k: read_split(args.cache, k, meta["splits"][k]) for k in TESTS}
    for seed in args.seeds:
        for arm in args.arms:
            start = time.monotonic()
            key, arch, mode = model_spec(arm)
            folder = args.runs / f"seed_{seed}" / arm
            folder.mkdir(parents=True, exist_ok=True)
            source = (args.prior if arm in BASELINES else args.runs) / f"seed_{seed}" / key
            info = source / ("metrics.json" if arm in BASELINES else "train.json")
            while not info.exists() and time.monotonic() - start < args.wait_seconds:
                time.sleep(3)
            train = json.loads(info.read_text())
            path = source / "weights.pt"
            digest = file_hash(path)
            if (train["seed"], train["arm"]) != (seed, key) or train.get("sha256", digest) != digest:
                raise ValueError(f"Invalid checkpoint for {source}")
            spec = dict(arm=arm, seed=seed, source=key, weights=digest, mode=mode,
                        params=train["params"], device=args.device, torch=str(torch.__version__))
            done = folder / "evaluation.json"
            if done.exists():
                saved = json.loads(done.read_text())
                if saved["spec"] != spec or any(saved["scores"][k]["sha256"] !=
                        file_hash(folder / f"{k}.csv") for k in TESTS):
                    raise ValueError(f"Changed inputs or outputs in {folder}")
                continue
            model = Probe(arch, rapm_mode=mode)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval().to(args.device)
            scores = {k: evaluate(model, sets[k], folder / f"{k}.csv", args.device) for k in TESTS}
            save_json(dict(spec=spec, scores=scores), done)
            print(seed, arm, "completed", round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    main()
