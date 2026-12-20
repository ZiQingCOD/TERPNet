"""Fully train TERPNet spatial / matched average / insertion from image pixels."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.spatial_data import pixels
from experiments.scale_train import save_json, file_hash
from terpnet import TERPNetLoss, build_model, set_seed
from terpnet.data import TRAIN_MEAN, TRAIN_STD

ARMS = {"local": "spatial", "mean": "spatial_mean", "insert": "insert"}
SEEDS = tuple(range(10, 16))
ROOT = Path(__file__).resolve().parents[1]


def normalize(rgb, device):
    x = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
    return (x / 255 - x.new_tensor(TRAIN_MEAN).view(1, 3, 1, 1)) / x.new_tensor(TRAIN_STD).view(1, 3, 1, 1)


def block(name):
    if name.startswith("sem."):
        return ".".join(name.split(".")[:2])
    return name.split(".")[0]


def initial_state(model):
    params = {}
    digest = hashlib.sha256()
    for name, tensor in model.named_parameters():
        if not tensor.requires_grad:
            raise ValueError(f"Frozen layer {name}")
        params[name] = tensor.detach().cpu().clone()
        digest.update(name.encode())
        digest.update(params[name].numpy().tobytes())
    return params, digest.hexdigest()


def delta_norm(model, initial):
    changed = {}
    for name, weight in model.named_parameters():
        delta = (weight.detach().cpu() - initial[name]).square().sum().item()
        key = block(name)
        changed[key] = changed.get(key, 0.0) + delta
    if any(not math.isfinite(v) or v <= 0 for v in changed.values()):
        raise ValueError(f"Nonfinite or unchanged parameter block: {changed}")
    return {k: math.sqrt(v) for k, v in changed.items()}


def order(n, seed, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    return rng.permutation(n), rng.random(n) < .5


def fit(cfg, seed, arm, state, images, masks, device, dest):
    cfg = deepcopy(cfg)
    cfg["model"]["rapm_mode"] = ARMS[arm]
    opt = cfg["train"]
    set_seed(seed, deterministic=True)
    model = build_model(cfg)
    model.sem.initialize(state)
    initial, init_id = initial_state(model)
    model.to(device).train()
    groups = [[], []]
    for name, param in model.named_parameters():
        groups[int(name.startswith("sem.encoder."))].append(param)
    rates = (opt["lr"], opt["lr"] * opt["backbone_lr_mult"])
    optimizer = torch.optim.AdamW([dict(params=p, lr=lr) for p, lr in zip(groups, rates)],
                                  foreach=True, weight_decay=opt["weight_decay"])
    criterion = TERPNetLoss(grad_weight=opt["grad_weight"], coarse_weight=opt["coarse_weight"])
    n = len(images)
    epochs, batch = opt["epochs"], opt["batch_size"]
    history, grads = [], {}
    steps = 0
    for epoch in range(epochs):
        start = time.monotonic()
        floor = opt["lr_min"] / opt["lr"]
        scale = floor + (1 - floor)*.5*(1 + math.cos(math.pi * epoch / max(1, epochs - 1)))
        for g, rate in zip(optimizer.param_groups, rates):
            g["lr"] = rate * scale
        indices, flips = order(n, seed, epoch)
        totals = []
        for i in range(0, n, batch):
            ix, flip = indices[i:i+batch], flips[i:i+batch]
            rgb = images[ix]
            gt = masks[ix]
            rgb[flip] = rgb[flip, :, ::-1]
            gt[flip] = gt[flip, :, ::-1]
            x = normalize(rgb, device)
            target = torch.from_numpy(gt).unsqueeze(1).to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            losses = criterion(model(x), target, model.grad_label(target))
            losses["loss"].backward()
            if not steps:
                norms = {}
                for name, p in model.named_parameters():
                    if p.grad is None:
                        raise RuntimeError(f"No gradient for {name}")
                    norms.setdefault(block(name), []).append(p.grad.detach().square().sum())
                grads = {k: torch.stack(v).sum().sqrt().item() for k, v in norms.items()}
                if not all(math.isfinite(v) and v > 0 for v in grads.values()):
                    raise RuntimeError(f"Invalid gradient: {grads}")
            optimizer.step()
            totals.append(torch.stack([losses["logs"][k] for k in ("seg", "grad", "coarse", "total")])*len(ix))
            steps += 1
        mean = (torch.stack(totals).sum(0)/n).tolist()
        if not np.isfinite(mean).all():
            raise ValueError("Non-finite loss")
        row = dict(epoch=epoch+1, steps=steps, images=n, head_lr=rates[0]*scale,
                   encoder_lr=rates[1]*scale, seconds=time.monotonic()-start,
                   shuffle=hashlib.sha256(indices.tobytes()+flips.tobytes()).hexdigest(),
                   **dict(zip(("seg", "grad", "coarse", "loss"), mean)))
        history.append(row)
        save_json(history, dest / "epochs.json")
        print(seed, arm, epoch+1, steps, round(mean[-1], 6), round(row["seconds"], 2), flush=True)
    model.cpu()
    changes = delta_norm(model, initial)
    ckpt = dest / "last.pth"
    torch.save(dict(cfg=cfg, model=model.state_dict(), epoch=epochs-1, seed=seed), ckpt.with_suffix(".tmp"))
    ckpt.with_suffix(".tmp").replace(ckpt)
    save_json(dict(seed=seed, arm=arm, initial=init_id, sha256=file_hash(ckpt), steps=steps,
                   parameters=sum(p.numel() for p in model.parameters()), history=history,
                   first_grad_l2=grads, weight_change_l2=changes), dest / "train.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--cfg", type=Path, default=ROOT/"configs/spatial/resnet18.json")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = p.parse_args()
    from torchvision.models import ResNet18_Weights
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        p.error("Repeated run identifier")
    torch.set_num_threads(2)
    args.runs.mkdir(exist_ok=True, parents=True)
    data = json.loads((args.cache / "manifest.json").read_text())
    rgb, gt, info = pixels(args.cache, "Train")
    cfg = json.loads(args.cfg.read_text())
    if data["splits"]["Train"] != info or cfg["data"]["size"] != info["side"]:
        raise ValueError("Training split or resolution mismatch")
    weights = ResNet18_Weights.IMAGENET1K_V1
    state = weights.get_state_dict(check_hash=True, progress=False)
    files = [*sorted((ROOT/"terpnet").glob("*.py")), Path(__file__).resolve(), ROOT/"experiments/spatial_data.py"]
    protocol = dict(config=cfg, torch=str(torch.__version__), device=args.device,
                    weights=weights.url, weights_sha256=file_hash(Path(torch.hub.get_dir())/"checkpoints"/Path(weights.url).name),
                    data_sha256=file_hash(args.cache/"manifest.json"), n=len(rgb),
                    code={str(path.relative_to(ROOT)): file_hash(path) for path in files})
    spec = args.runs / "protocol.json"
    if spec.exists() and json.loads(spec.read_text()) != protocol:
        raise ValueError("Settings or code changed. Use a fresh output directory.")
    save_json(protocol, spec)
    for seed in args.seeds:
        for arm in args.arms:
            folder = args.runs / f"seed_{seed}" / arm
            folder.mkdir(parents=True, exist_ok=True)
            completed = folder / "train.json"
            if completed.exists():
                stored = json.loads(completed.read_text())
                if (stored["seed"], stored["arm"], stored["sha256"]) != (seed, arm, file_hash(folder/"last.pth")):
                    raise ValueError("Inconsistent completed job")
                continue
            print("start", seed, arm, len(rgb), flush=True)
            fit(cfg, seed, arm, state, rgb, gt, args.device, folder)


if __name__ == "__main__":
    main()
