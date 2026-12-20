"""Post hoc foreground-area analysis on the same 224-square masks as paired_heads."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.paired_stats import PRIMARY, SPLITS, contrast, load_rows

BINS = ("<5%", "5% to <20%", ">=20%")


def area_bins(fractions):
    x = np.asarray(fractions)
    if not (np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()):
        raise ValueError("Invalid foreground fraction")
    return np.searchsorted([0.05, 0.20], x, side="right")


def effects(delta, bins):
    """Each seed contributes one average contrast per nonempty group."""
    if delta.ndim != 2 or delta.shape[1] != len(bins) or len(delta) < 2:
        raise ValueError("Expected a seed by image matrix")
    means = {key: delta[:, bins == i].mean(axis=1)
             for i, key in enumerate(BINS) if np.any(bins == i)}
    if BINS[0] in means and BINS[-1] in means:
        means["large_minus_small"] = means[BINS[-1]] - means[BINS[0]]
    return {k: contrast(v) for k, v in means.items()}


def read_areas(cache, split, meta):
    names, fractions = [], []
    for i in range(meta["batches"]):
        batch = torch.load(cache / split / f"{i:04d}.pt", weights_only=True, map_location="cpu")
        mask = batch["mask"].numpy()
        if mask.shape != (len(batch["names"]), 1, 224, 224) or mask.max() > 1 or mask.min() < 0:
            raise ValueError("Expected binary evaluation masks")
        names.extend(batch["names"])
        fractions.extend(mask.mean(axis=(1, 2, 3)))
    return names, fractions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args()
    cache, runs = args.cache, args.runs
    info = json.loads((cache / "manifest.json").read_text())
    if info != json.loads((runs / "protocol.json").read_text())["features"]:
        raise ValueError("Mismatched evaluation cache")
    seeds = json.loads((runs / "statistics.json").read_text())["seeds"]
    load_rows(runs, seeds)
    output = {"seeds": seeds, "post_hoc": True, "splits": {}}
    index = []
    for split in SPLITS:
        names, fractions = read_areas(cache, split, info["splits"][split])
        bins = area_bins(fractions)
        index.extend((split, n, a, BINS[b]) for n, a, b in zip(names, fractions, bins))
        block = output["splits"][split] = {
            "counts": {k: int((bins == i).sum()) for i, k in enumerate(BINS)}}
        scores = {}
        for arm in ("full", *PRIMARY):
            rows = []
            for seed in seeds:
                with (runs / f"seed_{seed}" / arm / f"{split}.csv").open() as f:
                    images = list(csv.DictReader(f))
                if [x["name"] for x in images] != names:
                    raise ValueError("Score and mask order differ")
                rows.append([[float(x[m]) for m in ("S_alpha", "MAE")] for x in images])
            scores[arm] = np.asarray(rows)
        for j, metric in enumerate(("S_alpha", "MAE")):
            block[metric] = {k: effects(scores["full"][:, :, j] - scores[k][:, :, j], bins)
                             for k in PRIMARY}
        print(split, block["counts"])
        for k, values in block["S_alpha"].items():
            print(k, {b: round(v["mean"], 6) for b, v in values.items()})
    with (runs / "fractions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "name", "foreground_fraction", "group"])
        writer.writerows(index)
    (runs / "area.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
