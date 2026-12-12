"""Efficiency report: Params / FLOPs / FPS -- the three numbers a 2025+ COD
reviewer asks for first.

    python tools/profile.py --cfg configs/v1_terpnet_cod10k.json --size 352
    python tools/profile.py --cfg configs/v2_terpnet_cod10k.json --compare configs/v1_terpnet_cod10k.json

FLOPs are counted with forward hooks on Conv2d/Linear (MACs * 2), batch 1,
``--size`` square input; FPS is measured with ``--warmup`` discarded iterations
and reported as mean +- std over ``--iters``, on the current device (record the
GPU model in the paper!).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from terpnet.engine import build_model, count_params   # noqa: E402


def flops(model, size=352, dev="cpu"):
    total = {"macs": 0}

    def hook(m, i, o):
        if isinstance(m, nn.Conv2d):
            out = o.shape
            k = m.kernel_size[0] * m.kernel_size[1]
            total["macs"] += (m.in_channels // m.groups) * out[1] * out[2] * out[3] * k
        elif isinstance(m, nn.Linear):
            total["macs"] += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, size, size, device=dev))
    for h in hs:
        h.remove()
    return total["macs"] * 2 / 1e9          # GFLOPs


@torch.no_grad()
def fps(model, size=352, dev="cpu", iters=30, warmup=10, half=False):
    model.eval()
    x = torch.randn(1, 3, size, size, device=dev)
    if half and dev == "cuda":
        model.half(); x = x.half()
    for _ in range(warmup):
        model(x)
    if dev == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return 1.0 / statistics.mean(ts), statistics.pstdev([1 / t for t in ts])


def breakdown(model, size=352, dev="cpu"):
    """Per-top-level-module parameters and FLOPs (Table 6 of the paper)."""
    import collections
    total_p = sum(p.numel() for p in model.parameters())
    macs = collections.Counter()
    handles = []
    for name, mod in model.named_children():
        for sub in mod.modules():
            if isinstance(sub, (nn.Conv2d, nn.Linear)):
                def hook(m, i, o, _n=name):
                    if isinstance(m, nn.Conv2d):
                        k = m.kernel_size[0] * m.kernel_size[1]
                        macs[_n] += (m.in_channels // m.groups) * o.shape[1] * o.shape[2] * o.shape[3] * k
                    else:
                        macs[_n] += m.in_features * m.out_features
                handles.append(sub.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, size, size, device=dev))
    for h in handles:
        h.remove()
    tot_m = sum(macs.values()) or 1
    print("| module | params (M) | share | GFLOPs | share |")
    print("|---|--:|--:|--:|--:|")
    for name, _ in model.named_children():
        p_n = sum(x.numel() for k, x in model.named_parameters() if k.split(".")[0] == name)
        if p_n == 0 and macs.get(name, 0) == 0:
            continue
        print(f"| {name} | {p_n/1e6:.3f} | {100*p_n/total_p:.1f} % | "
              f"{2*macs.get(name,0)/1e9:.2f} | {100*macs.get(name,0)/tot_m:.1f} % |")
    print(f"| **total** | **{total_p/1e6:.2f}** | 100 % | **{2*tot_m/1e9:.2f}** | 100 % |")


def report(cfg_path, size, dev, iters):
    cfg = json.load(open(cfg_path))
    model = build_model(cfg, dev)
    n = count_params(model)
    g = flops(model, size, dev)
    f, s = fps(model, size, dev, iters)
    return {"cfg": os.path.basename(cfg_path), "params_M": n / 1e6,
            "gflops": g, "fps": f, "fps_std": s, "size": size, "dev": str(dev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--breakdown", action="store_true",
                    help="print per-module parameters and FLOPs instead of the summary row")
    a = ap.parse_args()

    if a.breakdown:
        breakdown(build_model(json.load(open(a.cfg)), a.device), a.size, a.device)
        return

    rows = [report(c, a.size, a.device, a.iters) for c in [a.cfg] + a.compare]
    print("| model | Params (M) | GFLOPs | FPS | input | dev |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['cfg']} | {r['params_M']:.2f} | {r['gflops']:.1f} | "
              f"{r['fps']:.1f} ± {r['fps_std']:.1f} | {r['size']}² | {r['dev']} |")
    if a.json_out:
        json.dump(rows, open(a.json_out, "w"), indent=2)


if __name__ == "__main__":
    main()
