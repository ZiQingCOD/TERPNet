"""Controlled probe of the RAPM operator, without any benchmark data.

The paper states that inserting the reverse-attention response between channel groups
should be more robust than multiplying it onto the features, and that it does not
report the comparison. This script supplies a controlled, fully reproducible probe:

1. a synthetic camouflage task is generated procedurally (object = a textured region
   whose statistics are copied from the background, so the task requires local texture
   discrimination rather than colour matching);
2. the same architecture is trained with ``rapm_mode = insert`` and ``rapm_mode =
   multiply`` under identical seeds, budgets and augmentation;
3. both models are evaluated under four conditions of the coarse prediction *P^G*:

   * ``clean``      the learned coarse head, as at training time;
   * ``flat``       P^G replaced by a constant map (no localization information);
   * ``shift``      P^G spatially shifted by 8 px (mislocalized);
   * ``invert``     P^G with its sign flipped (systematically wrong).

   The hypothesis is that the multiplicative gate degrades faster than the additive
   channel when the coarse prediction is corrupted, because a wrong gate suppresses
   every channel at the affected location.

Usage
-----
    python tools/synthetic_probe.py --seeds 2 --epochs 12 --n-train 600 --size 96

It prints a Markdown table and writes ``synthetic_probe.json``. No benchmark dataset is
read; a full run takes a few minutes on a laptop CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from terpnet.backbone import gradient_label          # noqa: E402
from terpnet.engine import build_model, set_seed     # noqa: E402
from terpnet.losses import TERPNetLoss, weighted_bce  # noqa: E402
from terpnet.metrics import SODMetrics               # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# --------------------------------------------------------------------------- #
# synthetic camouflage generator
# --------------------------------------------------------------------------- #
def _fractal(h, w, rng, octaves=4, persistence=0.6):
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gh = max(2, int(h / 2 ** (octaves - o)))
        gw = max(2, int(w / 2 ** (octaves - o)))
        g = rng.normal(size=(gh, gw)).astype(np.float32)
        g = np.asarray(Image.fromarray(g).resize((w, h), Image.BICUBIC), np.float32)
        out += amp * g
        total += amp
        amp *= persistence
    out /= total
    return (out - out.mean()) / (out.std() + 1e-6)


def make_sample(size, rng, contrast=0.06, feather=2):
    """One (image, mask) pair: a textured object whose statistics match the background."""
    base = rng.uniform(0.25, 0.75, size=3).astype(np.float32)
    img = np.empty((size, size, 3), np.float32)
    for c in range(3):
        img[..., c] = base[c] + 0.10 * _fractal(size, size, rng)
    img = np.clip(img, 0, 1)

    # object geometry: randomly placed ellipse
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy, cx = rng.uniform(0.35, 0.65) * size, rng.uniform(0.35, 0.65) * size
    ry, rx = rng.uniform(0.14, 0.26) * size, rng.uniform(0.14, 0.26) * size
    d = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    alpha = np.clip((1.0 - d) * (size / (2 * feather)), 0, 1).astype(np.float32)[..., None]

    # object texture: a shifted copy of the background, with a small mean offset
    srcy, srcx = int(cy + rng.uniform(-8, 8)), int(cx + rng.uniform(-8, 8))
    src = np.roll(np.roll(img, srcy - int(cy), axis=0), srcx - int(cx), axis=1)
    obj = src + rng.normal(0, 0.01, size=src.shape).astype(np.float32)
    obj = obj + rng.choice([-1, 1]) * contrast

    out = img * (1 - alpha) + np.clip(obj, 0, 1) * alpha
    mask = (alpha[..., 0] > 0.5).astype(np.float32)
    if mask.sum() < 20:                       # degenerate geometry, retry
        return make_sample(size, rng, contrast, feather)
    return out, mask


def make_set(n, size, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n):
        im, m = make_sample(size, rng)
        xs.append(im)
        ys.append(m)
    x = np.stack(xs).transpose(0, 3, 1, 2)
    x = (x - MEAN[None, :, None, None]) / STD[None, :, None, None]
    return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(
        np.stack(ys)[:, None].astype(np.float32))


# --------------------------------------------------------------------------- #
# corruption of the coarse prediction
# --------------------------------------------------------------------------- #
def patch_coarse(model, mode):
    """Wrap ``model.coarse`` so that the probe can corrupt *P^G* at test time.

    The original ``forward`` is cached on the module so that repeated calls wrap the
    *unpatched* function; wrapping the previously patched one would compose the
    corruptions and silently make every condition identical.
    """
    if not hasattr(model.coarse, "_orig_forward"):
        model.coarse._orig_forward = model.coarse.forward
    orig = model.coarse._orig_forward

    def forward(t3, t4, t5):
        out = orig(t3, t4, t5)
        if mode == "clean":
            return out
        if mode == "flat":
            return torch.zeros_like(out)
        if mode == "shift":
            return torch.roll(out, shifts=8, dims=1).roll(shifts=8, dims=2)
        if mode == "invert":
            return -out
        raise ValueError(mode)

    model.coarse.forward = forward
    return model


# --------------------------------------------------------------------------- #
def train_one(cfg, x, y, seeds, epochs, bs, dev):
    set_seed(seeds, deterministic=True)
    model = build_model(cfg, dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = TERPNetLoss(grad_weight=cfg["train"].get("grad_weight", 1.0))
    n = x.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        model.train()
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            xb, yb = x[idx].to(dev), y[idx].to(dev)
            out = model(xb)
            res = crit(out, yb, gradient_label(yb))
            # The probe needs an informative coarse prediction to corrupt; the coarse
            # head therefore receives an auxiliary BCE here. The paper's model does
            # not use this term.
            pg = out["coarse"]
            pg = F.interpolate(pg, size=yb.shape[-2:], mode="bilinear",
                               align_corners=False) if pg.shape[-2:] != yb.shape[-2:] else pg
            loss = res["loss"] + 0.5 * weighted_bce(pg, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def coarse_stats(model, x, dev, bs=16):
    """Mean and standard deviation of sigma(P^G) over the validation set."""
    model.eval()
    vals = []
    for i in range(0, x.shape[0], bs):
        out = model(x[i:i + bs].to(dev))
        vals.append(torch.sigmoid(out["coarse"]).float().cpu().flatten())
    v = torch.cat(vals)
    return float(v.mean()), float(v.std())


@torch.no_grad()
def evaluate(model, x, y, mode, dev, bs=16):
    patch_coarse(model, mode)
    model.eval()
    m = SODMetrics()
    for i in range(0, x.shape[0], bs):
        out = model(x[i:i + bs].to(dev))["logits"].float().cpu()
        prob = torch.sigmoid(out)[:, 0].numpy()
        for p, g in zip(prob, y[i:i + bs, 0].numpy()):
            m.step(p, g)
    return m.get()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/terpnet_lite.json")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--variants", default="insert,multiply,plain_fusion",
                    help="comma-separated subset of insert,multiply,plain_fusion")
    ap.add_argument("--out", default="synthetic_probe.json")
    a = ap.parse_args()

    cfg = json.load(open(a.cfg))
    cfg["data"] = {"size": a.size}
    x, y = make_set(a.n_train, a.size, seed=1000)
    xv, yv = make_set(a.n_val, a.size, seed=2000)
    print(f"[data] train {tuple(x.shape)}  val {tuple(xv.shape)}", flush=True)

    VARIANTS = {
        "insert":       {},                                   # the paper's model
        "multiply":     {"rapm_mode": "multiply"},            # multiplicative gate
        "plain_fusion": {"use_git": False},                   # concat instead of interleaving
    }
    names = [v.strip() for v in a.variants.split(",")] if a.variants else list(VARIANTS)
    cfgs = {}
    for name in names:
        c = json.loads(json.dumps(cfg))
        c["model"].update(VARIANTS[name])
        cfgs[name] = c

    rows = []
    for mode, c in cfgs.items():
        for s in range(a.seeds):
            t0 = time.time()
            model = train_one(c, x, y, s, a.epochs, a.bs, a.device)
            mu, sd = coarse_stats(model, xv, a.device)
            res = {cond: evaluate(model, xv, yv, cond, a.device)
                   for cond in ("clean", "flat", "shift", "invert")}
            rows.append({"operator": mode, "seed": s, **{
                f"{cond}_{k}": v for cond, d in res.items() for k, v in d.items()
                if k in ("S_alpha", "E_phi", "F_beta_w", "MAE")}})
            print(f"[{mode} s{s}] coarse mu={mu:.3f} sd={sd:.3f} | "
                  f"clean S={res['clean']['S_alpha']:.4f} "
                  f"MAE={res['clean']['MAE']:.4f} | flat S={res['flat']['S_alpha']:.4f} "
                  f"| shift S={res['shift']['S_alpha']:.4f} "
                  f"| invert S={res['invert']['S_alpha']:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    print("\n| variant | clean S | flat S | shift S | invert S | mean degradation |")
    print("|---|--:|--:|--:|--:|--:|")
    for mode in names:
        sub = [r for r in rows if r["operator"] == mode]
        cl = np.mean([r["clean_S_alpha"] for r in sub])
        cells = [np.mean([r[f"{c}_S_alpha"] for r in sub])
                 for c in ("clean", "flat", "shift", "invert")]
        deg = np.mean([cells[0] - v for v in cells[1:]])
        print(f"| {mode} | {cells[0]:.4f} | {cells[1]:.4f} | {cells[2]:.4f} | "
              f"{cells[3]:.4f} | {deg:+.4f} |")

    json.dump({"rows": rows, "config": vars(a)}, open(a.out, "w"), indent=2)
    print(f"\n[out] {a.out}")


if __name__ == "__main__":
    main()
