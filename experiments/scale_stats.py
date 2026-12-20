"""Recompute all paired summaries from aligned image-level measurements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiments.area_diagnostic import area_bins, effects, BINS
from experiments.paired_stats import contrast, holm, summary
from experiments.scale_eval import ARMS, METRICS, model_spec
from experiments.scale_train import TESTS, MODES, file_hash, save_json
from tools.multi_seed import wilcoxon_exact

PRIMARY = ("fixed", "insert", "multiply")
FIELDS = (*METRICS, "foreground", "proxy", "natural_gate")


def read_scores(folder, split, reference, expected):
    path = folder / f"{split}.csv"
    spec = json.loads((folder / "evaluation.json").read_text())
    record = spec["scores"][split]
    if record["n"] != expected or file_hash(path) != record["sha256"]:
        raise ValueError(f"Invalid file or size in {path}")
    with path.open() as f:
        obs = list(csv.DictReader(f))
    names = [r["name"] for r in obs]
    if len(names) != expected or len(set(names)) != expected or names != reference.setdefault("names", names):
        raise ValueError(f"Missing or misaligned images in {path}")
    data = {k: np.array([float(x[k]) for x in obs]) for k in FIELDS}
    for k, v in data.items():
        upper = 1.00003 if k == "E_adaptive" else 1.000001
        if not np.isfinite(v).all() or v.min() < 0 or v.max() > upper:
            raise ValueError(f"Out-of-range {k} in {path}")
        if k in METRICS and abs(v.mean() - record[k]) > 1e-10:
            raise ValueError(f"Wrong mean {k} in {path}")
    if not np.array_equal(reference.setdefault("truth", data["foreground"]), data["foreground"]):
        raise ValueError(f"Ground truth differs in {path}")
    x = data["proxy"] ** 2
    if not np.allclose(x / (x + 0.01), data["natural_gate"], atol=2e-6):
        raise ValueError("Proxy and routing weights inconsistent")
    return data


def paired(values, primary=False):
    out = {k: contrast(values["adaptive"] - v) for k, v in values.items() if k != "adaptive"}
    out["auxiliary_bce"] = contrast(values["insert"] - values["full"])
    if primary:
        raw = [wilcoxon_exact(values["adaptive"], values[k]) for k in PRIMARY]
        for key, p, q in zip(PRIMARY, raw, holm(raw)):
            out[key].update(wilcoxon_p=p, holm_p=q)
    return out


def analyze(runs, seeds):
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Need at least two different seeds")
    protocol = json.loads((runs / "protocol.json").read_text())
    result = dict(seeds=seeds, splits={}, parameters={})
    rows = []
    settings = set()
    for split in TESTS:
        reference = {}
        n = protocol["cache"]["splits"][split]["count"]
        samples = {k: [] for k in ARMS}
        for seed in seeds:
            for arm in ARMS:
                folder = runs / f"seed_{seed}" / arm
                spec = json.loads((folder / "evaluation.json").read_text())["spec"]
                source, _, mode = model_spec(arm)
                if (spec["arm"], spec["seed"], spec["mode"], spec["source"]) != (arm, seed, mode, source):
                    raise ValueError(f"Incorrect evaluation in {folder}")
                settings.add((spec["device"], spec["torch"]))
                if result["parameters"].setdefault(arm, spec["params"]) != spec["params"]:
                    raise ValueError(f"Changing parameters for {arm}")
                if source in MODES:
                    orig = folder.parent / source
                    trained = json.loads((orig / "train.json").read_text())
                    if (trained["sha256"] != spec["weights"] or file_hash(orig / "weights.pt") != spec["weights"]
                            or len(trained["losses"]) != protocol["epochs"] or trained["arm"] != source
                            or trained["seed"] != seed or trained["params"] != spec["params"]):
                        raise ValueError(f"Wrong training state for {folder}")
                obs = read_scores(folder, split, reference, n)
                if arm in ("clamped", "inverted") and not np.allclose(
                        obs["proxy"], samples["adaptive"][-1]["proxy"], atol=1e-6):
                    raise ValueError("Intervention changed the underlying input")
                samples[arm].append(obs)
                rows.append(dict(split=split, seed=seed, arm=arm, n=n,
                                 **{k: obs[k].mean() for k in METRICS}))
        if len(settings) != 1 or len({result["parameters"][k] for k in MODES}) != 1:
            raise ValueError("Unmatched device, version or capacity")
        bins = area_bins(reference["truth"])
        counts = {label: int((bins == j).sum()) for j, label in enumerate(BINS)}
        block = result["splits"][split] = dict(n=n, counts=counts)
        for metric in METRICS:
            by_image = {arm: np.stack([v[metric] for v in values]) for arm, values in samples.items()}
            avg = {k: x.mean(1) for k, x in by_image.items()}
            primary = split == "NC4K" and metric == "S_alpha"
            block[metric] = dict(arms={k: summary(v) for k, v in avg.items()}, paired=paired(avg, primary))
            if metric == "S_alpha":
                block["area"] = {k: effects(by_image["adaptive"] - by_image[k], bins)
                                 for k in ARMS if k != "adaptive"}
        adaptive = samples["adaptive"]
        w = np.stack([v["natural_gate"] for v in adaptive])
        block["routing"] = dict(
            spearman=summary(np.array([spearmanr(v["foreground"], v["proxy"]).statistic for v in adaptive])),
            area_mae=summary(np.array([abs(v["foreground"]-v["proxy"]).mean() for v in adaptive])),
            gate=summary(w.mean(1)),
            by_area={b: summary(w[:, bins == i].mean(1)) for i, b in enumerate(BINS) if counts[b]})
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--out", type=Path, help="Separate destination for a partial check")
    args = parser.parse_args()
    if args.seeds != list(range(8)) and (not args.out or args.out.resolve() == args.runs.resolve()):
        parser.error("Use a separate --out for partial checks")
    result, rows = analyze(args.runs, args.seeds)
    target = args.out or args.runs
    target.mkdir(exist_ok=True, parents=True)
    with (target / "by_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(result, target / "statistics.json")
    for k in PRIMARY:
        item = result["splits"]["NC4K"]["S_alpha"]["paired"][k]
        print(k, item["mean"], item["ci95"], item["holm_p"])


if __name__ == "__main__":
    main()
