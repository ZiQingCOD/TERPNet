"""Smoke test: shapes, gradients, parameter count, metric sanity.

Run::

    python tools/selftest.py                 # 352x352, batch 2
    python tools/selftest.py --size 256 --v2

It fails loudly if any tensor leaves the expected shape or if a gradient does
not reach the texture branch, so it doubles as a regression test for the
implementation.
"""

from __future__ import annotations

import argparse
import sys
import os

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from terpnet.backbone import gradient_label                      # noqa: E402
from terpnet.metrics import mae, smeasure, emeasure, weighted_fmeasure  # noqa: E402
from terpnet.terpnet import TERPNet, TERPNetConfig               # noqa: E402


def run(size=352, bs=2, v2=False, verbose=True):
    cfg = TERPNetConfig(deep_supervision=v2, wavelet=v2, iterative=2 if v2 else 1,
                        dropout=0.1 if v2 else 0.0)
    model = TERPNet(cfg)
    n = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"[model] v{'2' if v2 else '1'}  params = {n/1e6:.2f} M")

    x = torch.randn(bs, 3, size, size)
    y = (torch.rand(bs, 1, size, size) > 0.7).float()
    out = model(x)

    assert out["logits"].shape == (bs, 1, size, size), out["logits"].shape
    assert out["coarse"].shape[-2:] == (size // 8, size // 8), out["coarse"].shape
    assert out["texture"].shape[-2:] == (size // 4, size // 4), out["texture"].shape
    assert out["texture_map"].shape[-2:] == (size // 4, size // 4)
    if v2:
        assert len(out["aux"]) == 2, len(out["aux"])

    from terpnet.losses import TERPNetLoss
    crit = TERPNetLoss(boundary_weight=1.0 if v2 else 0.0,
                       deep_supervision=cfg.deep_supervision)
    res = crit(out, y, gradient_label(y))
    res["loss"].backward()

    g = model.texture.proj.conv.weight.grad
    assert g is not None and torch.isfinite(g).all(), "no gradient into the texture branch"
    assert torch.isfinite(out["logits"]).all(), "NaN/Inf in logits"
    if verbose:
        print(f"[loss]  { {k: round(float(v), 4) for k, v in res['logs'].items()} }")
        print(f"[grad]  texture branch grad norm = {float(g.norm()):.4e}")

    # ---- metric invariants -------------------------------------------- #
    gt = torch.zeros(1, 1, 64, 64); gt[..., 16:48, 20:50] = 1.0
    p = gt.clone()
    vals = (mae(p, gt), smeasure(p, gt), emeasure(p, gt), weighted_fmeasure(p, gt))
    if verbose:
        print(f"[metrics] MAE={vals[0]:.4f} S={vals[1]:.6f} E={vals[2]:.6f} Fw={vals[3]:.6f}")
    assert vals[0] < 1e-6 and abs(vals[1] - 1) < 1e-6 and abs(vals[3] - 1) < 1e-6
    if verbose:
        print("OK")
    return model, n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--v2", action="store_true")
    a = ap.parse_args()
    run(a.size, a.bs, a.v2)
