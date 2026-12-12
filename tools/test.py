"""Evaluate a checkpoint on CAMO / COD10K / NC4K.

    python tools/test.py --cfg configs/v1_terpnet_cod10k.json \
        --ckpt runs/v1_s0/best.pth --splits CAMO COD10K NC4K --tta

Prints one Markdown table row per split, ready to paste into a manuscript:

    | TERPNet | S_alpha | E_phi | F_beta^w | MAE |
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from terpnet.engine import build_model, count_params, evaluate, make_test_loader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--splits", nargs="+", default=["CAMO", "COD10K", "NC4K"])
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    cfg = json.load(open(a.cfg))
    if a.tta:
        cfg["data"]["tta"] = True
    model = build_model(cfg, a.device)
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location=a.device, weights_only=False)
        key = "ema" if "ema" in sd else "model"
        model.load_state_dict(sd[key])
        print(f"[ckpt] {a.ckpt} ({key}), epoch={sd.get('epoch')}")
    print(f"[cfg] params={count_params(model)/1e6:.2f}M  tta={bool(cfg['data'].get('tta'))}")

    rows = {}
    for sp in a.splits:
        loader = make_test_loader(cfg, sp)
        m = evaluate(model, loader, a.device, tta=bool(cfg["data"].get("tta")))
        rows[sp] = m
        print(f"| TERPNet | {sp} | {m['S_alpha']:.4f} | {m['E_phi']:.4f} | "
              f"{m['F_beta_w']:.4f} | {m['MAE']:.4f} | n={m['n']} |")
    if a.json_out:
        json.dump(rows, open(a.json_out, "w"), indent=2)
        print(f"[out] {a.json_out}")


if __name__ == "__main__":
    main()
