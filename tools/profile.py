"""Synchronized batch-one FP32 forward latency and Conv2d/Linear FLOPs.

The timed interval covers model execution and device completion only. Inputs
are already on device. Reports include every raw measurement, including tails.
"""
from __future__ import annotations

import argparse
import collections
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

# Running a file directly would shadow the standard library profile module
# during the optimizer's lazy import of cProfile.
if (__name__ == "__main__" and not __package__
        and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent):
    sys.path.pop(0)

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terpnet import build_model
from terpnet.deploy import for_inference


def synchronize(dev):
    device = torch.device(dev)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type != "cpu":
        raise ValueError(f"Unsupported timing device {dev}")


def hardware(dev):
    if torch.device(dev).type == "cuda":
        return torch.cuda.get_device_name(dev)
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                       text=True).strip()
    return platform.processor() or platform.machine()


@torch.inference_mode()
def operations(model, x):
    """Count MACs at batch 1. Omit activation, BN, resize and memory traffic."""
    macs = collections.Counter()
    handles = []

    def make_hook(name):
        def hook(layer, inputs, out):
            k = layer.weight[0].numel()
            macs[name] += k * out.numel()
        return hook

    try:
        for name, layer in model.named_modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                handles.append(layer.register_forward_hook(make_hook(name.split(".")[0])))
        model.eval()(x)
    finally:
        for h in handles:
            h.remove()
    return macs


def breakdown(model, size=352, dev="cpu"):
    x = torch.randn(1, 3, size, size, device=dev)
    macs = operations(model, x)
    params = collections.Counter()
    for name, tensor in model.named_parameters():
        params[name.split(".")[0]] += tensor.numel()
    n, m = sum(params.values()), sum(macs.values())
    print("| module | params (M) | share | GFLOPs | share |")
    print("|---|--:|--:|--:|--:|")
    for name, count in params.items():
        print(f"| {name} | {count / 1e6:.4f} | {100 * count/n:.2f}% | "
              f"{2 * macs[name] / 1e9:.4f} | {100 * macs[name]/m:.2f}% |")
    print(f"| total | {n / 1e6:.4f} | 100% | {2 * m / 1e9:.4f} | 100% |")


@torch.inference_mode()
def time_forward(model, x, warmup, iters):
    if iters < 1 or warmup < 0:
        raise ValueError("Specify positive iters and nonnegative warmup")
    model.eval()
    for _ in range(warmup):
        model(x)
    synchronize(x.device)
    times = []
    for _ in range(iters):
        start = time.perf_counter_ns()
        model(x)
        synchronize(x.device)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return times


def summarize(times):
    mean = statistics.mean(times)
    return dict(mean_ms=mean, median_ms=statistics.median(times),
                p95_ms=float(np.percentile(times, 95)), sd_ms=statistics.pstdev(times),
                fps=1000 / mean, fps_std=statistics.pstdev(1000 / t for t in times))


def external_dgnet(root):
    """Optional local GewelsJI/DGNet checkout. No downloaded weights or modified files."""
    source = root.resolve() / "lib_pytorch"
    if not (source / "lib" / "DGNet.py").is_file():
        raise ValueError("Pass a DGNet checkout containing lib_pytorch/lib/DGNet.py")
    sys.path.insert(0, str(source))
    try:
        # The unused PVT path imports an obsolete torchvision utility.
        alias = "torchvision.models.utils"
        legacy = alias in sys.modules
        sys.modules.setdefault(alias, torch.hub)
        try:
            from lib.DGNet import DGNet, EfficientNet
        finally:
            if not legacy:
                sys.modules.pop(alias)
        # Construct the same EfficientNet graph without network I/O.
        with patch.object(EfficientNet, "from_pretrained", EfficientNet.from_name):
            nets = {
                "DGNet-S": DGNet(channel=32, arc="EfficientNet-B1", N=[8, 16, 32]),
                "DGNet": DGNet(channel=64, arc="EfficientNet-B4", N=[4, 8, 16]),
            }
    finally:
        sys.path.pop(0)
    hashes = {f.name: sha256(f.read_bytes()).hexdigest()
              for f in sorted((source / "lib").glob("*.py"))}
    return nets, hashes


def model_orders(models, count, rng, balanced):
    names = list(models)
    if balanced and count % len(names):
        raise ValueError("Balanced rounds must be a positive multiple of the number of models")
    for r in range(count):
        if not balanced or r % len(names) == 0:
            rng.shuffle(names)
        k = r % len(names) if balanced else 0
        yield names[k:] + names[:k]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cfg", required=True, type=Path)
    ap.add_argument("--compare", nargs="*", default=[], type=Path)
    ap.add_argument("--deploy", action="store_true", help="Also time the compact eval copy of --cfg")
    ap.add_argument("--dgnet-root", type=Path, help="Trusted local DGNet checkout (optional)")
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--balanced", action="store_true",
                    help="Rotate a seeded order so every model occupies every position equally often")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--breakdown", action="store_true")
    a = ap.parse_args()
    if min(a.rounds, a.size, a.iters, a.threads) < 1 or a.warmup < 0:
        ap.error("rounds, size, iters and threads must be positive and warmup nonnegative")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    x = torch.randn(1, 3, a.size, a.size).to(a.device)
    models, hashes = {}, {}
    for path in [a.cfg, *a.compare]:
        if path.name in models:
            ap.error(f"Duplicate configuration name {path.name}")
        torch.manual_seed(a.seed)
        models[path.name] = build_model(json.loads(path.read_text())).eval()
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()
    if a.breakdown:
        return breakdown(models[a.cfg.name].to(a.device), a.size, a.device)
    if a.deploy:
        models[a.cfg.stem + "_deploy"] = for_inference(models[a.cfg.name])
    if a.dgnet_root:
        nets, sources = external_dgnet(a.dgnet_root)
        models.update(nets)
        hashes.update(sources)
    order = []
    rows = {name: dict(cfg=name, dev=a.device, size=a.size, samples_ms=[])
            for name in models}
    for r, names in enumerate(model_orders(models, a.rounds, rng, a.balanced)):
        order.append(names)
        for name in names:
            net = models[name].to(a.device).eval()
            row = rows[name]
            if r == 0:
                row["params"] = sum(p.numel() for p in net.parameters())
                row["params_M"] = row["params"] / 1e6
                row["gflops"] = 2 * sum(operations(net, x).values()) / 1e9
            times = time_forward(net, x, a.warmup, a.iters)
            row["samples_ms"].append(times)
            print(f"Round {r + 1} {name} median {statistics.median(times):.3f} ms", flush=True)
            net.cpu()
    print("| model | M params | GFLOPs | mean ms | p50 ms | p95 ms | FPS |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, row in rows.items():
        row.update(summarize([t for run in row["samples_ms"] for t in run]))
        row["protocol"] = dict(torch=str(torch.__version__), platform=platform.platform(),
                               device=hardware(a.device), batch=1, dtype="float32",
                               scope="synchronized model forward, resident random input, random weights",
                               warmup_per_round=a.warmup, iters_per_round=a.iters, order=order,
                               seed=a.seed, threads=a.threads, balanced=a.balanced, sha256=hashes)
        print(f"| {name} | {row['params_M']:.3f} | {row['gflops']:.3f} | "
              f"{row['mean_ms']:.3f} | {row['median_ms']:.3f} | {row['p95_ms']:.3f} | "
              f"{row['fps']:.2f} |")
    if a.json_out:
        a.json_out.parent.mkdir(exist_ok=True, parents=True)
        a.json_out.write_text(json.dumps(list(rows.values()), indent=2) + "\n")


if __name__ == "__main__":
    main()
