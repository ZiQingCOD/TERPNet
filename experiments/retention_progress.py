"""Read-only progress for a running or interrupted paired training schedule."""
import argparse
import json
from pathlib import Path
from statistics import median


def read(file):
    return json.loads(file.read_text())


def progress(root, evaluation):
    cfg = read(root/"protocol.json")["config"]
    epochs = cfg["train"]["epochs"]
    arms = cfg["study"]["arms"]
    seeds = cfg["study"]["seeds"]
    total = len(seeds)*len(arms)
    finished = scored = count = 0
    elapsed = []
    current = []
    can_resume = 0
    for seed in seeds:
        for arm in arms:
            rel = Path(f"seed_{seed}")/arm
            folder = root/rel
            complete = (folder/"train.json").is_file()
            file = folder/("train.json" if complete else "progress.json")
            if not file.exists():
                continue
            rec = read(file)
            rows = rec["history"]
            n = len(rows)
            if (seed, arm) != (rec["seed"], rec["arm"]) or not 0 <= n <= epochs or (complete and n != epochs):
                raise ValueError(f"Inconsistent record in {folder}")
            count += n
            finished += int(complete)
            elapsed.extend(r["seconds"] for r in rows)
            if complete:
                can_resume += n
            else:
                # Optimizer checkpoints are saved every three epochs. At a save
                # boundary the new checkpoint can briefly lead the JSON history.
                saved = (n // 3)*3 if (folder/"resume.pth").exists() else 0
                can_resume += saved
                current.append(dict(seed=seed, arm=arm, epoch=n, saved_through=saved))
            scored += int(all((evaluation/rel/f"epoch_{e:02d}"/(s+".json")).is_file()
                              for e in cfg["study"]["checkpoints"]
                              for s in (["NC4K", "CAMO", "COD10K", "CHAMELEON"] if e == epochs else ["NC4K"])))
    return dict(complete_fits=finished, evaluated_fits=scored, planned_fits=total,
                recorded_epochs=count, planned_epochs=total*epochs, saved_epochs=can_resume,
                unfinished=current, median_recorded_seconds=round(median(elapsed), 1) if elapsed else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(progress(args.runs, args.eval), indent=2))
