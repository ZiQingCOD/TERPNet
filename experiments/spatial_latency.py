"""Balanced synchronized latency of trained networks at batch one."""
import argparse
from pathlib import Path
import platform
import random

import torch
from experiments.scale_train import save_json
from experiments.spatial_eval import get_model
from experiments.spatial_external import checkpoints
from experiments.spatial_train import ARMS
from tools.profile import hardware, model_orders, operations, summarize, time_forward


@torch.inference_mode()
def timing(models, x, count, rng, warmup, iters):
    samples = {k: [] for k in models}
    details = {}
    for name, m in models.items():
        macs = operations(m, x)
        details[name] = dict(params=sum(p.numel() for p in m.parameters()),
                             conv_linear_macs=dict(macs), conv_linear_gflops=2*sum(macs.values())/1e9)
    schedule = list(model_orders(models, count, rng, True))
    for i, names in enumerate(schedule):
        for k in names:
            samples[k].append(time_forward(models[k], x, warmup, iters))
        print(x.shape[-1], i+1, names, flush=True)
    for k, rounds in samples.items():
        details[k].update(samples_ms=rounds, **summarize([v for r in rounds for v in r]))
    return dict(schedule=schedule, models=details)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--order-seed", type=int, default=124)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--sizes", nargs="+", type=int, default=[224, 352])
    ap.add_argument("--dgnet-root", type=Path)
    ap.add_argument("--pvt", action="store_true")
    a = ap.parse_args()
    if a.pvt and not a.dgnet_root:
        ap.error("Provide --dgnet-root to include PVT")
    torch.set_num_threads(2)
    models, hashes, sources = {}, {}, {}
    for arm in ARMS:
        models[arm], rec = get_model(a.runs/f"seed_{a.seed}"/arm, a.device)
        if rec["seed"] != a.seed or rec["arm"] != arm:
            raise ValueError("Unexpected model identity")
        hashes[arm] = rec["sha256"]
    if a.dgnet_root:
        nets, meta, sources = checkpoints(a.dgnet_root, a.pvt)
        for name, model in nets.items():
            models[name] = model.eval().to(a.device)
            hashes[name] = meta[name]["sha256"]
    rounds = a.rounds if a.rounds is not None else max(1, 6//len(models))*len(models)
    if rounds < 1 or rounds % len(models):
        ap.error("Use a positive multiple of the model count")
    rng = random.Random(a.order_seed)
    gen = torch.Generator().manual_seed(a.order_seed)
    report = dict(seed=a.seed, order_seed=a.order_seed, warmup=a.warmup, iters=a.iters, rounds=rounds,
                  device=a.device, hardware=hardware(a.device), torch=str(torch.__version__),
                  system=platform.system(), release=platform.release(), macos=platform.mac_ver()[0],
                  threads=torch.get_num_threads(), dtype="float32", batch=1, checkpoints=hashes,
                  external_sources=sources, sizes={})
    for size in a.sizes:
        x = torch.randn((1, 3, size, size), generator=gen).to(a.device)
        report["sizes"][str(size)] = timing(models, x, rounds, rng, a.warmup, a.iters)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    save_json(report, a.out)


if __name__ == "__main__":
    main()
