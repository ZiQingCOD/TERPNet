"""Re-score locally supplied DGNet snapshots on the paired 224 evaluation grid.

This compares existing weights, not training procedures or published benchmark scores.
"""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.scale_eval import METRICS
from experiments.scale_train import TESTS, file_hash, save_json
from terpnet.data import CODList, discover_pairs
from terpnet.metrics import smeasure, emeasure
from tools.profile import external_dgnet


def load_external(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    # from_name omits the ImageNet classifier. The feature extractor never calls it.
    extra = set(state) - set(model.state_dict())
    if extra and extra != {"context_encoder._fc.weight", "context_encoder._fc.bias"}:
        raise ValueError(f"Unexpected state keys {sorted(extra)}")
    model.load_state_dict({k: v for k, v in state.items() if k not in extra}, strict=True)
    return sorted(extra)


@torch.inference_mode()
def score(model, loader, device, dest):
    rows = []
    for x, target, names in loader:
        pred = model(x.to(device))[0].sigmoid().cpu().numpy()[:, 0]
        gt = target.numpy()[:, 0]
        if pred.shape != gt.shape:
            raise ValueError("Unexpected prediction shape")
        for p, g, name in zip(pred, gt, names):
            rows.append((name, smeasure(p, g), float(np.abs(p - g).mean(dtype=np.float64)),
                         emeasure(p, g), g.mean()))
    avg = np.asarray([r[1:4] for r in rows]).mean(axis=0)
    if len(rows) != len(loader.dataset) or not np.isfinite(avg).all():
        raise ValueError("Incomplete scoring")
    with dest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", *METRICS, "foreground"])
        writer.writerows(rows)
    return dict(n=len(rows), sha256=file_hash(dest), **dict(zip(METRICS, avg.tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dgnet-root", "data", "runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True, parents=True)
    meta = json.loads((args.runs / "protocol.json").read_text())["cache"]
    models, hashes = external_dgnet(args.dgnet_root)
    report = dict(device=args.device, torch=str(torch.__version__), sources=hashes,
                  batch=args.batch, size=224, normalization="raw sigmoid", models={})
    for name, model in models.items():
        path = args.dgnet_root / "lib_pytorch" / "snapshot" / (name + ".pth")
        omitted = load_external(model, path)
        item = report["models"][name] = dict(sha256=file_hash(path), omitted=omitted, scores={})
        model.eval().to(args.device)
        for split in TESTS:
            root = args.data / "Test" / split
            pairs = discover_pairs(str(root / "Imgs"), str(root / "GT"))
            digest = sha256()
            for pair in pairs:
                for p in pair:
                    digest.update(sha256(Path(p).read_bytes()).digest())
            if digest.hexdigest() != meta["splits"][split]["sha256"]:
                raise ValueError(f"Image or mask mismatch in {split}")
            loader = DataLoader(CODList(pairs, size=224), shuffle=False, batch_size=args.batch,
                                num_workers=args.workers)
            dest = args.out / f"{name}_{split}.csv"
            item["scores"][split] = score(model, loader, args.device, dest)
            print(name, split, item["scores"][split], flush=True)
        model.cpu()
    save_json(report, args.out / "external.json")


if __name__ == "__main__":
    main()
