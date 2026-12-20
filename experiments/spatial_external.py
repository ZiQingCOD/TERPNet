"""Score supplied DGNet checkpoints on the identical pixel cache and metrics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import torch

from experiments.scale_external import load_external
from experiments.scale_train import file_hash, save_json
from experiments.spatial_data import pixels
from experiments.spatial_eval import TESTS, evaluate
from tools.profile import external_dgnet


class Prediction(torch.nn.Module):
    cfg = SimpleNamespace(rapm_mode=None)

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x):
        return {"logits": self.base(x)[0]}


def checkpoints(root, pvt):
    models, hashes = external_dgnet(root)
    if pvt:
        source = sys.modules["lib.DGNet"]
        # The complete segmentation checkpoint supplies all backbone weights.
        constructor = source.pvt_v2_b3
        with patch.object(source, "pvt_v2_b3", lambda pretrained: constructor(pretrained=False)):
            models["DGNet-PVTv2-B3"] = source.DGNet(channel=64, arc="PVTv2-B3", N=[4, 8, 16])
    meta = {}
    for name, model in models.items():
        path = root/"lib_pytorch"/"snapshot"/(name+".pth")
        if name == "DGNet-PVTv2-B3":
            state = torch.load(path, map_location="cpu", weights_only=True)
            # This checkout comments out the unused ImageNet head.
            omitted = sorted(set(state) - set(model.state_dict()))
            if omitted and omitted != ["context_encoder.head.bias", "context_encoder.head.weight"]:
                raise ValueError(f"Unexpected state keys {omitted}")
            model.load_state_dict({k: v for k, v in state.items() if k not in omitted}, strict=True)
        else:
            omitted = load_external(model, path)
        meta[name] = dict(sha256=file_hash(path), omitted=omitted)
    return models, meta, hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("dgnet-root", "cache", "runs", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    ap.add_argument("--pvt", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((a.runs/"protocol.json").read_text())
    if file_hash(a.cache/"manifest.json") != spec["data_sha256"]:
        raise ValueError("Different pixel cache")
    splits = json.loads((a.cache/"manifest.json").read_text())["splits"]
    datasets = {k: pixels(a.cache, k) for k in TESTS}
    if any(d[2] != splits[k] for k, d in datasets.items()):
        raise ValueError("Modified evaluation split")
    nets, meta, hashes = checkpoints(a.dgnet_root, a.pvt)
    report = dict(device=a.device, batch=a.batch, torch=str(torch.__version__), data_sha256=spec["data_sha256"],
                  sources=hashes, models=meta)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for name, model in nets.items():
            folder = a.out/name
            folder.mkdir(exist_ok=True)
            net = Prediction(model).eval().to(a.device)
            scores = meta[name]["scores"] = {}
            for split, data in datasets.items():
                rec = evaluate(net, data, folder, split, a.device, pool, a.batch, a.workers)
                scores[split] = rec["model"]
                print(name, split, rec, flush=True)
            net.cpu()
            save_json(report, a.out/"progress.json")
    save_json(report, a.out/"external.json")


if __name__ == "__main__":
    main()
