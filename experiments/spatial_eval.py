"""Evaluate end-to-end checkpoints with optional within-fit spatial interventions."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from experiments.scale_train import file_hash, save_json
from experiments.spatial_data import pixels, SIZES
from experiments.spatial_metrics import METRICS, score_batch
from experiments.spatial_train import ARMS, SEEDS, normalize
from terpnet import build_model
from terpnet.spatial import local_gate

TESTS = tuple(k for k in SIZES if k != "Train")
ABLATIONS = ("spatial_mean", "spatial_shift", "spatial_no_texture",
             "spatial_no_uncertainty", "spatial_no_range")


def get_model(folder, device):
    record = json.loads((folder / "train.json").read_text())
    source = folder / "last.pth"
    if file_hash(source) != record["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    state = torch.load(source, map_location="cpu", weights_only=True)
    cfg = state["cfg"]
    if (state["seed"] != record["seed"] or state["epoch"] != cfg["train"]["epochs"] - 1
            or cfg["model"]["rapm_mode"] != ARMS[record["arm"]]):
        raise ValueError("Incorrect run metadata")
    net = build_model(cfg)
    net.load_state_dict(state["model"], strict=True)
    return net.to(device).eval(), record


def local_forward(net, x, interventions):
    """Cache only within this inference call. The interventions reuse this image's encoder."""
    if net.training or net.cfg.rapm_mode != "spatial" or net.cfg.iterative != 1:
        raise ValueError("Use the single-pass local model in eval mode")
    sem = net.sem(x)
    t1 = net.tem(net.texture(net.wavelet(x)))
    p = F.interpolate(net.coarse(*sem), size=t1.shape[-2:], mode="bilinear", align_corners=False)
    r = 1 - p.sigmoid()
    outputs = {}
    gate = local_gate(t1, r)
    for mode in ("model", *interventions):
        w = gate if mode == "model" else local_gate(t1, r, mode)
        t = t1
        for stage in net.rapm.stages:
            t = stage(t, r, w)
        fused = net.git(r + t + p, sem)
        logits, _ = net.ncd(*(net.drop(z) for z in fused))
        outputs[mode] = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return outputs, 1 - gate


def write_scores(folder, split, rows, routing):
    summary = {}
    for mode, obs in rows.items():
        dest = folder / f"{split}_{mode}.csv"
        cols = ["name", *METRICS]
        if mode == "model":
            cols.append("weighted_F")
            if routing:
                cols.extend(["insertion_band", "insertion_rest"])
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerows(obs)
        tmp.replace(dest)
        data = {}
        for j, name in enumerate(cols[1:], 1):
            x = np.array([r[j] for r in obs if r[j] != ""], dtype=float)
            if not len(x) or not np.isfinite(x).all() or x.min() < -1e-6 or x.max() > 1.00004:
                raise ValueError(f"Invalid {name} in {dest}")
            data[name] = float(x.mean())
        summary[mode] = dict(n=len(obs), sha256=file_hash(dest), **data)
    return summary


@torch.inference_mode()
def evaluate(net, dataset, folder, split, device, pool, batch, workers):
    images, masks, meta = dataset
    local = net.cfg.rapm_mode == "spatial"
    interventions = ABLATIONS if local and split == "NC4K" else ()
    rows = {mode: [] for mode in ("model", *interventions)}
    pending = deque()

    def collect():
        for key, result in pending.popleft().result().items():
            rows[key].extend(result)

    for i in range(0, len(images), batch):
        sl = slice(i, i+batch)
        x = normalize(images[sl], device)
        if local:
            out, insertion = local_forward(net, x, interventions)
            if i == 0:
                torch.testing.assert_close(out["model"], net(x)["logits"], atol=1e-5, rtol=1e-5)
            weights = insertion[:, 0].cpu().numpy()
        else:
            out, weights = {"model": net(x)["logits"]}, None
        preds = {k: v.sigmoid()[:, 0].cpu().numpy() for k, v in out.items()}
        if len(pending) >= workers * 2:
            collect()
        payload = (meta["names"][sl], masks[sl], preds, weights)
        pending.append(pool.submit(score_batch, payload))
    while pending:
        collect()
    for v in rows.values():
        if [r[0] for r in v] != meta["names"]:
            raise ValueError("Invalid order or dropped samples")
    return write_scores(folder, split, rows, local)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    p.add_argument("--wait-seconds", type=int, default=0)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if min(args.workers, args.batch) < 1:
        p.error("Use positive worker and batch counts")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    protocol = json.loads((args.runs / "protocol.json").read_text())
    if file_hash(args.cache / "manifest.json") != protocol["data_sha256"]:
        raise ValueError("Mismatched manifest")
    info = json.loads((args.cache / "manifest.json").read_text())
    datasets = {k: pixels(args.cache, k) for k in TESTS}
    if any(obs[2] != info["splits"][k] for k, obs in datasets.items()):
        raise ValueError("Wrong evaluation cache")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed in args.seeds:
            for arm in args.arms:
                folder = args.runs / f"seed_{seed}" / arm
                start = time.monotonic()
                while not (folder / "train.json").exists() and time.monotonic() - start < args.wait_seconds:
                    time.sleep(4)
                net, rec = get_model(folder, args.device)
                if (seed, arm) != (rec["seed"], rec["arm"]):
                    raise ValueError("Model identity mismatch")
                spec = dict(sha256=rec["sha256"], batch=args.batch, torch=str(torch.__version__),
                            device=args.device, cv2=cv2.__version__, seed=seed, arm=arm)
                out = folder / "eval"
                out.mkdir(exist_ok=True)
                for key, dataset in datasets.items():
                    path = out / f"{key}.json"
                    if path.exists():
                        old = json.loads(path.read_text())
                        if old["spec"] != spec or any(file_hash(out / f"{key}_{k}.csv") != v["sha256"]
                                                      for k, v in old["scores"].items()):
                            raise ValueError(f"Incompatible existing results in {out}")
                        continue
                    start = time.monotonic()
                    print("start", seed, arm, key, flush=True)
                    scores = evaluate(net, dataset, out, key, args.device, pool, args.batch, args.workers)
                    save_json(dict(spec=spec, scores=scores), path)
                    print("done", seed, arm, key, round(time.monotonic()-start, 2), flush=True)
                del net


if __name__ == "__main__":
    main()
