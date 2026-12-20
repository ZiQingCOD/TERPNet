"""Post hoc controls separating spatial redistribution from mean insertion strength."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from experiments.paired_stats import contrast, summary
from experiments.scale_train import file_hash, save_json
from experiments.spatial_data import pixels
from experiments.spatial_eval import get_model, write_scores
from experiments.spatial_metrics import METRICS, score_batch
from experiments.spatial_train import SEEDS, normalize
from terpnet.spatial import local_gate

REFERENCES = {"intact": "model", "no_u": "spatial_no_uncertainty", "no_texture": "spatial_no_texture"}
NAMES = (*REFERENCES, "reduced", "matched_texture_off", "multiply", "insert")
PAIRS = (("no_u", "reduced"), ("reduced", "intact"), ("matched_texture_off", "intact"),
         ("no_texture", "matched_texture_off"), ("multiply", "intact"), ("insert", "intact"))


def average(x):
    return x.mean((-2, -1), keepdim=True)


def reduce_to(x, target):
    """Both uses have pointwise target <= x, so no clipping-induced mean shift."""
    return x * (average(target) / average(x).clamp_min(1e-12)).clamp(0, 1)


def insertion_maps(t, r):
    a = 1 - local_gate(t, r)
    b = 1 - local_gate(t, r, "spatial_no_uncertainty")
    c = 1 - local_gate(t, r, "spatial_no_texture")
    return dict(intact=a, no_u=b, no_texture=c, reduced=reduce_to(a, b),
                matched_texture_off=reduce_to(c, a), multiply=torch.zeros_like(a), insert=torch.ones_like(a))


def forward(net, x):
    sem = net.sem(x)
    t = net.tem(net.texture(net.wavelet(x)))
    p = F.interpolate(net.coarse(*sem), size=t.shape[-2:], mode="bilinear", align_corners=False)
    r = 1 - p.sigmoid()
    maps = insertion_maps(t, r)
    scores = {}
    for name, a in maps.items():
        z = t
        for stage in net.rapm.stages:
            z = stage(z, r, 1-a)
        fused = net.git(r + z + p, sem)
        y, _ = net.ncd(*(net.drop(level) for level in fused))
        scores[name] = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False).sigmoid()[:, 0]
    return scores, maps


@torch.inference_mode()
def evaluate(folder, dataset, seed, dest, device, pool):
    src = folder/"eval"
    old = json.loads((src/"NC4K.json").read_text())
    model, rec = get_model(folder, device)
    if (rec["arm"], rec["seed"], rec["sha256"]) != ("local", seed, old["spec"]["sha256"]):
        raise ValueError("Checkpoint identity mismatch")
    images, masks, meta = dataset
    batch = old["spec"]["batch"]
    pending, values = deque(), []
    rows = {k: [] for k in NAMES}

    def collect():
        for k, obs in pending.popleft().result().items():
            rows[k].extend(obs)

    for i in range(0, len(images), batch):
        sl = slice(i, i+batch)
        x = normalize(images[sl], device)
        pred, maps = forward(model, x)
        if not i:
            torch.testing.assert_close(model(x)["logits"].sigmoid()[:, 0], pred["intact"], atol=1e-5, rtol=1e-5)
        values.append(torch.cat([average(maps[k]).flatten(1) for k in NAMES], 1).cpu().numpy())
        payload = (meta["names"][sl], masks[sl], {k: v.cpu().numpy() for k, v in pred.items()}, None)
        if len(pending) >= 6:
            collect()
        pending.append(pool.submit(score_batch, payload))
    while pending:
        collect()
    amounts = dict(zip(NAMES, np.concatenate(values).astype(float).T))
    errors = [float(np.abs(amounts[a]-amounts[b]).max()) for a, b in (PAIRS[0], PAIRS[2])]
    if not max(errors) < 2e-6 or any([x[0] for x in obs] != meta["names"] for obs in rows.values()):
        raise ValueError("Mean matching or sample order failed")
    drift = {}
    for name, mode in REFERENCES.items():
        path = src/f"NC4K_{mode}.csv"
        if file_hash(path) != old["scores"][mode]["sha256"]:
            raise ValueError("Reference modified")
        with path.open() as f:
            old_rows = list(csv.DictReader(f))
        if [x["name"] for x in old_rows] != meta["names"]:
            raise ValueError("Reference order mismatch")
        expected = np.array([[float(x[k]) for k in METRICS] for x in old_rows])
        new = np.array([x[1:] for x in rows[name]])
        drift[name] = float(abs(expected-new).max())
        if not drift[name] < 1e-5:
            raise ValueError(f"Reproduction mismatch {drift}")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"amount.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", *NAMES])
        w.writerows(zip(meta["names"], *amounts.values()))
    scores = write_scores(dest, "NC4K", rows, False)
    return dict(seed=seed, sha256=rec["sha256"], mean_error=errors, max_drift=drift, scores=scores,
                insertion={k: float(x.mean()) for k, x in amounts.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "cache", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data = pixels(a.cache, "NC4K")
    protocol = json.loads((a.runs/"protocol.json").read_text())
    path = a.cache/"manifest.json"
    if file_hash(path) != protocol["data_sha256"] or data[2] != json.loads(path.read_text())["splits"]["NC4K"]:
        raise ValueError("Cache mismatch")
    fits = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for seed in SEEDS:
            dest = a.out/f"seed_{seed}"
            fit = evaluate(a.runs/f"seed_{seed}"/"local", data, seed, dest, a.device, pool)
            fits.append(fit)
            save_json(fit, dest/"scores.json")
            print(seed, fit["mean_error"], fit["max_drift"], fit["insertion"], flush=True)
    result = dict(seeds=SEEDS, device=a.device, amounts={}, metrics={})
    for name in NAMES:
        result["amounts"][name] = summary(np.array([f["insertion"][name] for f in fits]))
    for k in METRICS:
        v = {name: np.array([f["scores"][name][k] for f in fits]) for name in NAMES}
        result["metrics"][k] = dict(modes={n: summary(x) for n, x in v.items()},
                                    differences={f"{i}_minus_{j}": contrast(v[i]-v[j]) for i, j in PAIRS})
    save_json(result, a.out/"statistics.json")


if __name__ == "__main__":
    main()
