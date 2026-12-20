"""Verify dense insertion equivalence, including shared input gradients and logits."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terpnet import build_model
from terpnet.engine import load_evaluation_weights
from terpnet.deploy import fold_response, for_inference
from terpnet.ops import SplitConcat


def compare_modules():
    rows = []
    for groups in (1, 2, 4, 8):
        for seed in range(5):
            torch.manual_seed(seed)
            m = SplitConcat(32, m=groups).double().eval()
            x = torch.randn(2, 32, 17, 19, dtype=torch.float64, requires_grad=True)
            r = torch.rand(2, 1, 17, 19, dtype=torch.float64, requires_grad=True)
            y = m(x, r)
            z = fold_response(m)(x, r)
            w = torch.randn_like(y)
            a = torch.autograd.grad(y, (x, r), w)
            b = torch.autograd.grad(z, (x, r), w)
            row = {"groups": groups, "seed": seed}
            for name, u, v in zip(("output", "d_texture", "d_response"), (y, *a), (z, *b)):
                torch.testing.assert_close(u, v, rtol=1e-11, atol=1e-11)
                row[name] = float((u - v).abs().max().detach())
            rows.append(row)
    return rows


@torch.inference_mode()
def compare_model(path, device, checkpoint=None):
    torch.manual_seed(0)
    cfg = json.loads(Path(path).read_text())
    net = build_model(cfg).eval()
    if checkpoint:
        load_evaluation_weights(net, checkpoint)
    compact = for_inference(net)
    net.to(device)
    compact.to(device)
    rows = []
    for size in (96, 193, 352):
        x = torch.randn(1, 3, size, size).to(device)
        a, b = net(x), compact(x)
        row = {"size": size}
        for name in ("logits", "texture", "texture_map", "coarse"):
            u, v = a[name].cpu(), b[name].cpu()
            torch.testing.assert_close(u, v, rtol=1e-4, atol=1e-5)
            row[name] = float((u - v).abs().max())
        rows.append(row)
    return dict(params=[sum(p.numel() for p in m.parameters()) for m in (net, compact)],
                cfg=Path(path).name, checkpoint=bool(checkpoint), device=device, errors=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cfg", default="configs/terpnet_cod.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ckpt")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    report = {"layer_fp64": compare_modules(),
              "network_fp32": compare_model(args.cfg, args.device, args.ckpt)}
    print(report["network_fp32"])
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
