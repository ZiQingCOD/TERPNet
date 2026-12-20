"""Fit paired scale-routing heads without loading any test tensor."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from experiments.paired_heads import Probe, read_split, train
from terpnet import count_params, set_seed

MODES = {"adaptive": "scale_adaptive", "fixed": "scale_fixed",
         "insert": "insert", "multiply": "multiply_matched"}
TESTS = ("NC4K", "COD10K", "CAMO", "CHAMELEON")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(obj, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    args = parser.parse_args()
    args.batch, args.epochs, args.coarse_weight = 32, 2, 0.5
    torch.set_num_threads(2)
    meta = json.loads((args.cache / "manifest.json").read_text())
    if set(meta["splits"]) != {"Train", *TESTS}:
        raise ValueError("Use cache_features --extra-tests")
    data, names = read_split(args.cache, "Train", meta["splits"]["Train"])
    blocked = {row["excluded"] for row in meta["exclusions"]}
    if not blocked.issubset(names) or len(blocked) >= len(names):
        raise ValueError("Inconsistent split audit")
    keep = torch.tensor([i for i, n in enumerate(names) if n not in blocked])
    data = [arr.index_select(0, keep) for arr in data]
    args.runs.mkdir(parents=True, exist_ok=True)
    spec = args.runs / "protocol.json"
    source = Path(__file__).resolve().parents[1]
    files = ["experiments/paired_heads.py", "experiments/scale_train.py",
             *[str(p.relative_to(source)) for p in sorted((source / "terpnet").glob("*.py"))]]
    protocol = dict(cache=meta, train_count=len(keep), epochs=2, batch=32, lr=0.001,
                    coarse_weight=0.5, modes=MODES, device=args.device, torch=str(torch.__version__),
                    code={f: file_hash(source / f) for f in files})
    if spec.exists() and json.loads(spec.read_text()) != protocol:
        raise ValueError("Protocol or source changed. Choose a new runs directory.")
    save_json(protocol, spec)
    print("Training", len(keep), flush=True)
    for seed in args.seeds:
        for arm, mode in MODES.items():
            folder = args.runs / f"seed_{seed}" / arm
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "weights.pt"
            done = folder / "train.json"
            if done.exists():
                if file_hash(path) != json.loads(done.read_text())["sha256"]:
                    raise ValueError(f"Checkpoint mismatch in {folder}")
                continue
            print(seed, arm, flush=True)
            set_seed(seed, deterministic=True)
            net = Probe("full", rapm_mode=mode).to(args.device)
            losses = train(net, data, seed, args)
            torch.save(net.cpu().state_dict(), path)
            save_json(dict(seed=seed, arm=arm, params=count_params(net),
                           losses=losses, sha256=file_hash(path)), done)


if __name__ == "__main__":
    main()
