"""Evaluate a checkpoint on CAMO / COD10K / NC4K.

    python tools/test.py --cfg configs/terpnet_cod.json \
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

from terpnet.engine import build_model, evaluate, make_test_loader, load_evaluation_weights  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--deploy", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["CAMO", "COD10K", "NC4K"])
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    cfg = json.load(open(a.cfg))
    if a.tta:
        cfg["data"]["tta"] = True
    model = build_model(cfg, a.device)
    key, epoch = load_evaluation_weights(model, a.ckpt)
    print(f"[ckpt] {a.ckpt} ({key}), epoch={epoch}")
    if a.deploy:
        from terpnet.deploy import for_inference
        model = for_inference(model)
    print(f"[cfg] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M  tta={bool(cfg['data'].get('tta'))}")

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
