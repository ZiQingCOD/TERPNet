"""Training / evaluation engine.

Protocol of Section 3.1: Adam, cosine annealing ``1e-4 -> 1e-5``, batch 36,
100 epochs, 352x352.  Beyond that protocol the engine provides:

* ``--seeds``        repeated runs with recorded seed-level variance;
* ``val_split``      checkpoint selection on a held-out slice instead of the
                     test set (the reported run selected nothing, which is a
                     reviewer objection in itself);
* ``ema``            exponential moving average of the weights (cheap variance
                     reduction, common in the COD SOTA table);
* ``--deterministic`` cuDNN determinism for bit-reproducible reruns.
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from dataclasses import asdict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .backbone import gradient_label
from .data import CODList, TrainCfg, build_list, discover_pairs, eval_transform
from .losses import TERPNetLoss
from .metrics import SODMetrics
from .terpnet import TERPNet

__all__ = ["set_seed", "build_model", "Trainer", "evaluate", "count_params"]


# --------------------------------------------------------------------------- #
def set_seed(seed: int, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_model(cfg: dict, device="cpu"):
    from .terpnet import TERPNetConfig
    keys = set(TERPNetConfig.__dataclass_fields__)
    tcfg = TERPNetConfig(**{k: v for k, v in cfg.get("model", {}).items() if k in keys})
    return TERPNet(tcfg).to(device)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
class Trainer:
    def __init__(self, cfg: dict, device="cpu", out_dir="runs/default"):
        self.cfg = cfg
        self.dev = torch.device(device)
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.model = build_model(cfg, self.dev)
        self.ema = None
        if cfg.get("train", {}).get("ema"):
            import copy
            self.ema = copy.deepcopy(self.model).eval()
            for p in self.ema.parameters():
                p.requires_grad_(False)

        t = cfg.get("train", {})
        lr = t.get("lr", 1e-4)
        self.opt = torch.optim.Adam(
            self.model.param_groups(t.get("lr", 1e-4), t.get("backbone_lr_mult", 1.0))
            if t.get("discriminative_lr") else self.model.parameters(),
            lr=lr, weight_decay=t.get("weight_decay", 0.0))
        self.epochs = t.get("epochs", 100)
        self.warmup = t.get("warmup_epochs", 0)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, self._lr_lambda)
        self.amp = bool(t.get("amp", False)) and self.dev.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp) if self.amp \
            else torch.amp.GradScaler("cpu", enabled=False)
        self.crit = TERPNetLoss(grad_weight=t.get("grad_weight", 1.0),
                                boundary_weight=t.get("boundary_weight", 0.0),
                                deep_supervision=cfg.get("model", {}).get(
                                    "deep_supervision", False))
        self.ema_decay = t.get("ema_decay", 0.999)
        self.clip = t.get("grad_clip", 0.0)
        self.best = {"score": -1.0, "epoch": -1}
        self.log_path = os.path.join(out_dir, "log.csv")
        self._log_init()

    # ------------------------------------------------------------------ #
    def _lr_lambda(self, ep):
        t = self.cfg.get("train", {})
        if self.warmup and ep < self.warmup:
            return (ep + 1) / self.warmup
        prog = (ep - self.warmup) / max(1, self.epochs - self.warmup)
        eta_min = t.get("lr_min", 1e-5) / max(1e-12, t.get("lr", 1e-4))
        return eta_min + (1 - eta_min) * 0.5 * (1 + np.cos(np.pi * min(1.0, prog)))

    def _log_init(self):
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(["epoch", "lr", "loss", "seg", "grad",
                                        "val_S", "val_E", "val_F", "val_MAE", "sec"])

    def _log(self, row):
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _ema_update(self):
        if self.ema is None:
            return
        d = self.ema_decay
        for pe, pm in zip(self.ema.state_dict().values(), self.model.state_dict().values()):
            if pe.dtype.is_floating_point:
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            else:
                pe.copy_(pm)

    def train_epoch(self, loader, epoch):
        self.model.train()
        agg = {"total": 0.0, "seg": 0.0, "grad": 0.0}
        n = 0
        for x, y, _ in loader:
            x, y = x.to(self.dev, non_blocking=True), y.to(self.dev, non_blocking=True)
            g = gradient_label(y)
            with torch.autocast(device_type=self.dev.type, enabled=self.amp):
                out = self.model(x)
                res = self.crit(out, y, g)
            self.opt.zero_grad(set_to_none=True)
            self.scaler.scale(res["loss"]).backward()
            if self.clip:
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.scaler.step(self.opt)
            self.scaler.update()
            self._ema_update()
            n += 1
            for k in agg:
                agg[k] += float(res["logs"].get(k, 0.0))
        self.sched.step()
        return {k: v / max(1, n) for k, v in agg.items()}

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def validate(self, loader):
        model = self.ema if self.ema is not None else self.model
        model.eval()
        m = SODMetrics()
        for x, y, _ in loader:
            if x.dim() == 5:                      # flip-TTA
                x = x.flatten(0, 1)
                logits = self.model(x)["logits"].float()
                logits = (logits.view(-1, 3, *logits.shape[-2:])).mean(1, keepdim=True)
            else:
                logits = self.model(x.to(self.dev))["logits"].float().cpu()
            prob = torch.sigmoid(logits)[:, 0].numpy()
            for p, g in zip(prob, y[:, 0].numpy()):
                m.step(p, g)
        return m.get()

    # ------------------------------------------------------------------ #
    def run(self, train_loader, val_loader=None, max_epochs=None,
            resume=False, save_every=1):
        ep_total = max_epochs or self.epochs
        start_ep = 0
        ckpt = os.path.join(self.out, "last.pth")
        if resume and os.path.exists(ckpt):
            sd = torch.load(ckpt, map_location=self.dev, weights_only=False)
            self.model.load_state_dict(sd["model"])
            if "opt" in sd:
                self.opt.load_state_dict(sd["opt"])
            if "sched" in sd:
                self.sched.load_state_dict(sd["sched"])
            start_ep = int(sd.get("epoch", -1)) + 1
            print(f"[resume] {ckpt}: continuing at epoch {start_ep}", flush=True)
        for ep in range(start_ep, ep_total):
            t0 = time.time()
            tr = self.train_epoch(train_loader, ep)
            val = self.validate(val_loader) if val_loader is not None else {}
            score = val.get("S_alpha", 0.0) + val.get("E_phi", 0.0) - val.get("MAE", 0.0)
            if val and score > self.best["score"]:
                self.best = {"score": score, "epoch": ep, **{k: v for k, v in val.items()}}
                self.save("best.pth", ep)
            if save_every and (ep + 1) % save_every == 0:
                self.save("last.pth", ep, with_opt=True)
            self._log([ep, self.opt.param_groups[0]["lr"], tr["total"], tr["seg"],
                       tr["grad"], val.get("S_alpha", ""), val.get("E_phi", ""),
                       val.get("F_beta_w", ""), val.get("MAE", ""),
                       round(time.time() - t0, 1)])
            print(f"[{ep:03d}] loss={tr['total']:.4f} "
                  f"{' '.join(f'{k}={v:.4f}' for k, v in val.items() if k != 'n')} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        self.save("last.pth", ep_total - 1)
        return self.best

    # ------------------------------------------------------------------ #
    def save(self, name, epoch, with_opt=False):
        """Atomic write: a crash mid-save cannot leave a truncated checkpoint."""
        sd = {"model": self.model.state_dict(), "epoch": epoch,
              "cfg": self.cfg, "best": self.best}
        if self.ema is not None:
            sd["ema"] = self.ema.state_dict()
        if with_opt:
            sd["opt"] = self.opt.state_dict()
            sd["sched"] = self.sched.state_dict()
        path = os.path.join(self.out, name)
        tmp = path + ".tmp"
        torch.save(sd, tmp)
        os.replace(tmp, path)

    def load(self, path, use_ema=True):
        sd = torch.load(path, map_location=self.dev, weights_only=False)
        key = "ema" if (use_ema and "ema" in sd) else "model"
        (self.ema if key == "ema" else self.model).load_state_dict(sd[key])
        return sd


# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device="cpu", tta=False):
    model.eval()
    m = SODMetrics()
    for x, y, _ in loader:
        if tta:
            x = x.to(device).flatten(0, 1) if x.dim() == 5 else x.to(device)
            logits = model(x)["logits"].float()
            if logits.shape[0] != y.shape[0]:
                logits = logits.view(-1, 3, *logits.shape[-2:]).mean(1, keepdim=True)
            logits = logits.cpu()
        else:
            logits = model(x.to(device))["logits"].float().cpu()
        prob = torch.sigmoid(logits)[:, 0].numpy()
        for p, g in zip(prob, y[:, 0].numpy()):
            m.step(p, g)
    return m.get()


def make_loaders(cfg: dict, seed=0):
    d = cfg["data"]
    tcfg = TrainCfg(size=d.get("size", 352),
                    multi_scale=tuple(d.get("multi_scale", ())),
                    rotation=d.get("rotation", 10.0),
                    vflip=d.get("vflip", 0.0),
                    scale_range=tuple(d.get("scale_range", (0.75, 1.25))))
    train_pairs = discover_pairs(d["train_imgs"], d["train_gts"]) if "train_imgs" in d \
        else build_list(d["root"], "train")
    ds_tr = CODList(train_pairs, train=True, cfg=tcfg)

    val_loader = None
    if d.get("val_imgs"):
        vp = discover_pairs(d["val_imgs"], d["val_gts"])
        val_loader = DataLoader(CODList(vp, size=d.get("size", 352)),
                                batch_size=d.get("eval_batch", 1), shuffle=False,
                                num_workers=d.get("workers", 4))
    bs = cfg.get("train", {}).get("batch_size", 36)
    nw = d.get("workers", 4)
    tr_loader = DataLoader(ds_tr, batch_size=bs, shuffle=True,
                           num_workers=nw, drop_last=len(ds_tr) >= bs,
                           pin_memory=torch.cuda.is_available(),
                           persistent_workers=nw > 0)
    return tr_loader, val_loader


def make_test_loader(cfg: dict, split: str):
    d = cfg["data"]
    if "test_splits" in d and split in d["test_splits"]:
        sp = d["test_splits"][split]
        pairs = discover_pairs(sp["imgs"], sp["gts"])
    elif "test_imgs" in d:
        pairs = discover_pairs(d["test_imgs"], d["test_gts"])
    else:
        pairs = build_list(d["root"], split)
    return DataLoader(CODList(pairs, size=d.get("size", 352),
                              flip_tta=bool(d.get("tta", False))),
                      batch_size=d.get("eval_batch", 1), shuffle=False,
                      num_workers=d.get("workers", 4))
