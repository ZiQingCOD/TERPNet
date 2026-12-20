"""Exploratory training-set calibration of a frozen route on NC4K."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.paired_heads import Probe, read_split
from experiments.paired_stats import contrast, summary
from experiments.scale_eval import evaluate, METRICS
from experiments.scale_train import file_hash, save_json


def fit_affine(proxy, truth):
    x, y = np.asarray(proxy, dtype=float), np.asarray(truth, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2 or not np.isfinite([x, y]).all():
        raise ValueError("Invalid calibration pairs")
    centered = x - x.mean()
    var = float(centered @ centered)
    slope = max(0., float(centered @ (y - y.mean())) / var) if var > 1e-12 else 0.
    return slope, float(y.mean() - slope*x.mean())


def adjust(slope, intercept):
    def replace_gate(module, inputs):
        t, reverse, _ = inputs
        a = (1 - reverse).mean((-2, -1), keepdim=True)
        corrected = (slope*a + intercept).clamp(0, 1)
        return t, reverse, corrected.square() / (corrected.square() + 0.01)
    return replace_gate


@torch.inference_mode()
def training_pairs(model, data, indices, device):
    x, y = [], []
    for batch in indices.split(32):
        levels = [z.index_select(0, batch).to(device, dtype=torch.float32) for z in data[1:-1]]
        logits = model.coarse(*(p(v) for p, v in zip(list(model.proj)[1:], levels)))
        x.extend(logits.sigmoid().mean((1, 2, 3)).cpu().tolist())
        y.extend(data[-1].index_select(0, batch).numpy().mean(axis=(1, 2, 3)).tolist())
    return x, y


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "cache", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(2)
    protocol = json.loads((args.runs / "protocol.json").read_text())
    cache = json.loads((args.cache / "manifest.json").read_text())
    if cache != protocol["cache"]:
        raise ValueError("Cache mismatch")
    args.out.mkdir(exist_ok=True, parents=True)
    train, names = read_split(args.cache, "Train", cache["splits"]["Train"])
    excluded = {e["excluded"] for e in cache["exclusions"]}
    keep = torch.tensor([i for i, k in enumerate(names) if k not in excluded])
    if len(keep) != protocol["train_count"]:
        raise ValueError("Different training exclusion list")
    fits = []
    for seed in range(8):
        base = args.runs / f"seed_{seed}" / "adaptive"
        path = base / "weights.pt"
        digest = file_hash(path)
        if digest != json.loads((base / "train.json").read_text())["sha256"]:
            raise ValueError("Weights mismatch")
        model = Probe("full", rapm_mode="scale_adaptive")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval().to(args.device)
        x, y = training_pairs(model, train, keep, args.device)
        a, b = fit_affine(x, y)
        fits.append(dict(seed=seed, slope=a, intercept=b, sha256=digest))
        with (args.out / f"fit_{seed}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "proxy", "foreground"])
            writer.writerows(zip([names[i] for i in keep.tolist()], x, y))
        print(seed, a, b, flush=True)
    save_json(fits, args.out / "coefficients.json")
    del train
    test = read_split(args.cache, "NC4K", cache["splits"]["NC4K"])
    before, after = [], []
    for fit in fits:
        seed = fit["seed"]
        base = args.runs / f"seed_{seed}" / "adaptive"
        model = Probe("full", rapm_mode="scale_adaptive")
        model.load_state_dict(torch.load(base / "weights.pt", map_location="cpu", weights_only=True))
        model.eval().to(args.device)
        for stage in model.rapm.stages:
            stage.register_forward_pre_hook(adjust(fit["slope"], fit["intercept"]))
        out = args.out / f"NC4K_{seed}.csv"
        evaluate(model, test, out, args.device)
        with out.open() as f:
            rows = list(csv.DictReader(f))
        with (base / "NC4K.csv").open() as f:
            original = list(csv.DictReader(f))
        if [v["name"] for v in rows] != [v["name"] for v in original]:
            raise ValueError("Image mismatch")
        proxy = np.array([float(v["proxy"]) for v in rows])
        np.testing.assert_allclose(proxy, [float(v["proxy"]) for v in original], atol=1e-6)
        truth = np.array([float(v["foreground"]) for v in rows])
        for series, obs, x in [(before, original, proxy), (after, rows, np.clip(
                fit["slope"]*proxy + fit["intercept"], 0, 1))]:
            scores = {m: np.mean([float(v[m]) for v in obs]) for m in METRICS}
            small = x[truth < .05]
            series.append(dict(**scores, area_mae=abs(x-truth).mean(),
                               small_gate=np.mean(small**2 / (small**2+.01))))
        print("evaluated", seed, flush=True)
    result = {}
    for metric in before[0]:
        orig, cal = [np.array([i[metric] for i in seq]) for seq in (before, after)]
        result[metric] = dict(original=summary(orig), calibrated=summary(cal), delta=contrast(cal-orig))
    save_json(result, args.out / "calibration.json")


if __name__ == "__main__":
    main()
