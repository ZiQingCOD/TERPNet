"""Synchronized latency for the five trained recovery arms, last epoch, first seed."""
import argparse
from pathlib import Path
import platform
import random

import torch

from experiments.retention_eval import network
from experiments.retention_train import read, save_json, file_hash
from experiments.spatial_latency import timing
from tools.profile import hardware


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(2)
    path = args.runs/"protocol.json"
    cfg, spec = read(path)["config"], file_hash(path)
    side, seed = cfg["data"]["size"], cfg["study"]["seeds"][0]
    models, hashes = {}, {}
    for arm in cfg["study"]["arms"]:
        folder = args.runs/f"seed_{seed}"/arm
        if read(folder/"train.json")["arm"] != arm or read(folder/"train.json")["seed"] != seed:
            raise ValueError("Timing checkpoint identity mismatch")
        models[arm], hashes[arm] = network(folder, cfg["train"]["epochs"], spec, args.device)
    result = dict(seed=seed, epoch=cfg["train"]["epochs"], batch=1, dtype="float32", size=side, hashes=hashes,
                  device=args.device, hardware=hardware(args.device), torch=str(torch.__version__),
                  system=platform.system(), macos=platform.mac_ver()[0], threads=torch.get_num_threads(),
                  warmup=10, iters=40, rounds=len(models)*2, sessions={})
    for i in (212, 213):
        x = torch.randn(1, 3, side, side, generator=torch.Generator().manual_seed(i)).to(args.device)
        result["sessions"][str(i)] = timing(models, x, result["rounds"], random.Random(i),
                                             result["warmup"], result["iters"])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save_json(result, args.out)


if __name__ == "__main__":
    main()
