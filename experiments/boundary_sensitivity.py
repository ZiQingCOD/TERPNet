"""Post hoc weighting and deletion checks for the fixed primary contrast."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def sensitivity(stats, scores):
    seeds = stats["seeds"]
    groups = stats["milestones"]["30"]
    splits = [k for k in groups if k != "Macro"]
    if len(set(seeds)) != 6 or len(seeds) != 6 or len(splits) != 4:
        raise ValueError("Expected six paired seeds and four benchmarks.")
    differences = {}
    sizes = {}
    for split in splits:
        for seed in seeds:
            arms = {}
            for row in scores:
                arm = row["arm"]
                if (int(row["seed"]) != seed or row["split"] != split or row["mode"] != "model"
                        or int(row["epoch"]) != 30 or arm not in ("boundary", "uniform")):
                    continue
                n = int(row["n"])
                if arm in arms or n <= 0 or sizes.setdefault(split, n) != n:
                    raise ValueError("Duplicate arm or inconsistent sample count.")
                arms[arm] = float(row["boundary_F"])
            differences[seed, split] = arms["boundary"] - arms["uniform"]

    def macro(pairs, datasets):
        return mean(differences[i, k] for i in pairs for k in datasets)

    primary = groups["Macro"]["boundary_F"]["boundary_minus"]["uniform"]
    for i, seed in enumerate(seeds):
        if abs(macro([seed], splits) - primary["values"][i]) > 1e-12:
            raise ValueError("Paired differences disagree with the saved analysis.")
    return {
        "primary": macro(seeds, splits),
        "sample_counts": sizes,
        "image_weighted": mean(sum(differences[i, k] * sizes[k] for k in splits)
                               / sum(sizes.values()) for i in seeds),
        "omit_seed": {str(i): macro([j for j in seeds if j != i], splits) for i in seeds},
        "omit_dataset": {k: macro(seeds, [j for j in splits if j != k]) for k in splits},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    stats = json.loads((args.summary / "statistics.json").read_text())
    with (args.summary / "scores.csv").open(newline="") as stream:
        result = sensitivity(stats, list(csv.DictReader(stream)))
    print(json.dumps(result, indent=2, allow_nan=False))
