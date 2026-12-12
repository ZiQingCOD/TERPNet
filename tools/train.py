"""Train TERPNet.

    python tools/train.py --cfg configs/v1_terpnet_cod10k.json --seed 0 \
        --out runs/v1_s0 --val-split 0.1

If ``--val-split > 0`` the training list is randomly split and the checkpoint is
selected on the held-out slice.  ``--dry`` runs 2 iterations on a synthetic
batch, which is how the pipeline is smoke-tested without the datasets.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from terpnet.data import CODList, TrainCfg                     # noqa: E402
from terpnet.engine import Trainer, count_params, set_seed     # noqa: E402


def synthetic_batches(n=2, bs=2, size=352, dev="cpu"):
    for _ in range(n):
        x = torch.randn(bs, 3, size, size, device=dev)
        y = (torch.rand(bs, 1, size, size, device=dev) > 0.7).float()
        yield x, y, ["synthetic"] * bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-split", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/last.pth if it exists")
    a = ap.parse_args()

    cfg = json.load(open(a.cfg))
    out = a.out or f"runs/{os.path.splitext(os.path.basename(a.cfg))[0]}_s{a.seed}"
    set_seed(a.seed, a.deterministic)
    tr = Trainer(cfg, device=a.device, out_dir=out)
    print(f"[cfg] {a.cfg}  params={count_params(tr.model)/1e6:.2f}M  dev={a.device}")

    if a.dry:
        for x, y, _ in synthetic_batches(2, size=cfg["data"].get("size", 352),
                                        dev=a.device):
            tr.model.train()
            from terpnet.backbone import gradient_label
            res = tr.crit(tr.model(x), y, gradient_label(y))
            tr.opt.zero_grad(set_to_none=True)
            res["loss"].backward()
            tr.opt.step()
            print("dry step:", {k: round(float(v), 4) for k, v in res["logs"].items()})
        print("dry run OK")
        return

    from terpnet.engine import make_loaders
    tr_loader, _ = make_loaders(cfg, seed=a.seed)
    val_loader = None
    if a.val_split > 0:
        n = len(tr_loader.dataset)
        idx = torch.randperm(n, generator=torch.Generator().manual_seed(a.seed)).tolist()
        k = int(n * a.val_split)
        val_ds = Subset(tr_loader.dataset, idx[:k])
        train_ds = Subset(tr_loader.dataset, idx[k:])
        tr_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"],
                               shuffle=True, num_workers=cfg["data"].get("workers", 4),
                               drop_last=True, pin_memory=True)
        # validation uses deterministic resize, no augmentation
        cfg_v = json.loads(json.dumps(cfg))
        tr_loader.dataset.dataset.train = False      # type: ignore[attr-defined]
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2)

    best = tr.run(tr_loader, val_loader, max_epochs=a.epochs,
                  resume=a.resume, save_every=1)
    print("[best]", best)
    json.dump(best, open(os.path.join(out, "best.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
