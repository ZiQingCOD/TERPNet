"""Paired frozen-feature diagnostic, separate from end-to-end TERPNet.

python -m experiments.paired_heads --cache runs/features --out runs/paired --device mps
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from terpnet import (CoarseHead, GIT, NCD, RAPMStream, TEM, TERPNetLoss,
                     count_params, gradient_label, set_seed)
from terpnet.metrics import smeasure
from terpnet.ops import ConvBR
from terpnet.terpnet import PlainFusion

ARMS = ("full", "rapm_only", "gate", "contiguous", "tem_rapm", "rapm_git")
SPLITS = ("COD10K", "CAMO")


class Probe(nn.Module):
    """Use the released modules on a shared, fixed pyramid. No test-time fitting."""
    def __init__(self, arm, *, rapm_mode=None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        cg, channels = 16, (32, 48, 64)
        self.proj = nn.ModuleList(ConvBR(c, d, 1) for c, d in
                                  zip((32, 56, 160, 448), (cg, *channels)))
        self.coarse = CoarseHead(channels, mid=16)
        self.rapm = RAPMStream(cg, m=4, stages=3,
                               mode=rapm_mode or ("multiply_matched" if arm == "gate" else "insert"))
        self.ncd = NCD(channels, mid=32)
        self.edge = nn.Conv2d(cg, 1, 1)
        # Allocate in fixed order for identical initialization of every shared tensor.
        tem = TEM(cg, mid=8)
        git = GIT(cg, channels, interleave=arm != "contiguous")
        plain = nn.ModuleList(PlainFusion(cg, ci) for ci in channels)
        self.tem = nn.Identity() if arm in ("rapm_only", "rapm_git") else tem
        self.git = None if arm in ("rapm_only", "tem_rapm") else git
        self.plain = plain if self.git is None else None

    def forward(self, features, size):
        x, *sem = [p(f) for p, f in zip(self.proj, features)]
        coarse = self.coarse(*sem)
        cg, _, _ = self.rapm(self.tem(x), coarse)
        fused = (self.git(cg, sem) if self.git is not None else
                 [p(cg, f) for p, f in zip(self.plain, sem)])
        logits, _ = self.ncd(*fused)
        return dict(logits=F.interpolate(logits, (size, size), mode="bilinear",
                                         align_corners=False),
                    coarse=coarse, texture=cg, texture_map=self.edge(cg))


def read_split(cache, name, meta):
    """Preallocate CPU storage once. The cache contains FP16 features, byte masks."""
    offset = 0
    names = []
    for i in range(meta["batches"]):
        d = torch.load(cache / name / f"{i:04d}.pt", map_location="cpu", weights_only=True)
        arrays = [*d["features"], d["mask"]]
        if i == 0:
            data = [a.new_empty((meta["count"], *a.shape[1:])) for a in arrays]
        k = len(d["names"])
        for dst, src in zip(data, arrays):
            dst[offset:offset+k].copy_(src)
        names.extend(d["names"])
        offset += k
    if offset != meta["count"] or len(set(names)) != offset:
        raise ValueError(f"Incomplete or repeated images in {name}")
    return data, names


def train(net, train_data, seed, args):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    criterion = TERPNetLoss(grad_weight=1.0, coarse_weight=getattr(args, "coarse_weight", 0.0))
    rng = torch.Generator().manual_seed(seed)
    n = len(train_data[0])
    history = []
    for epoch in range(args.epochs):
        t0 = time.monotonic()
        net.train()
        losses = []
        for idx in torch.randperm(n, generator=rng).split(args.batch):
            *features, mask = [z.index_select(0, idx).to(args.device, dtype=torch.float32)
                               for z in train_data]
            target = F.interpolate(mask, (56, 56), mode="nearest")
            output = net(features, 56)
            loss = criterion(output, target, gradient_label(target))["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach() * len(idx))
        mean = float(torch.stack(losses).sum() / n)
        if not np.isfinite(mean):
            raise ArithmeticError("Non-finite training loss")
        history.append(mean)
        print(f"epoch {epoch + 1}, loss {mean:.5f}, {time.monotonic()-t0:.1f}s", flush=True)
    return history


@torch.inference_mode()
def score(net, dataset, args, output):
    net.eval()
    data, names = dataset
    rows = []
    for i in range(0, len(names), args.batch):
        sl = slice(i, i + args.batch)
        features = [z[sl].to(args.device, dtype=torch.float32) for z in data[:-1]]
        pred = net(features, 224)["logits"].sigmoid()[:, 0].cpu().numpy()
        gt = data[-1][sl, 0].numpy()
        for p, g, name in zip(pred, gt, names[sl]):
            rows.append((name, smeasure(p, g), float(np.abs(p-g).mean(dtype=np.float64))))
    with output.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "S_alpha", "MAE"])
        w.writerows(rows)
    values = np.array([r[1:] for r in rows])
    if not np.isfinite(values).all():
        raise ArithmeticError("Non-finite evaluation")
    s, mae = values.mean(0)
    return dict(n=len(rows), S_alpha=float(s), MAE=float(mae))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True, parents=True)
    info = json.loads((args.cache / "manifest.json").read_text())
    protocol = dict(features=info, epochs=args.epochs, batch=args.batch,
                    device=args.device, torch=str(torch.__version__), resolution=224,
                    train_mask=56, lr=0.001, version=1)
    config = args.out / "protocol.json"
    if config.exists() and json.loads(config.read_text()) != protocol:
        raise ValueError("Different protocol in output directory")
    config.write_text(json.dumps(protocol, indent=2) + "\n")
    datasets = {k: read_split(args.cache, k, meta) for k, meta in info["splits"].items()}
    # Excluded features never enter a train step or any running statistic.
    blocked = {r["excluded"] for r in info["exclusions"]}
    train_data, names = datasets.pop("Train")
    keep = torch.tensor([i for i, name in enumerate(names) if name not in blocked])
    if len(names) - len(keep) != len(blocked) or not len(keep):
        raise ValueError("Cache does not match split audit")
    for j, z in enumerate(train_data):
        train_data[j] = z.index_select(0, keep)
    print("Training images", len(keep), flush=True)
    for seed in args.seeds:
        for arm in args.arms:
            folder = args.out / f"seed_{seed}" / arm
            folder.mkdir(parents=True, exist_ok=True)
            result = folder / "metrics.json"
            if result.exists():
                continue
            print(arm, seed, flush=True)
            start = time.monotonic()
            set_seed(seed, deterministic=True)
            net = Probe(arm).to(args.device)
            losses = train(net, train_data, seed, args)
            torch.save(net.cpu().state_dict(), folder / "weights.pt")
            net.to(args.device)
            scores = {sp: score(net, datasets[sp], args, folder / f"{sp}.csv") for sp in SPLITS}
            res = dict(arm=arm, seed=seed, params=count_params(net), losses=losses, scores=scores)
            tmp = result.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, indent=2) + "\n")
            tmp.replace(result)
            print(scores, f"{time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
