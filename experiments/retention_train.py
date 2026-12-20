"""Paired end-to-end training with deterministic splits and resumable AdamW state."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights

from experiments.scale_train import file_hash, save_json
from experiments.spatial_data import pixels
from experiments.spatial_train import ROOT, block, initial_state, delta_norm, normalize, order
from terpnet import build_model, set_seed

ARMS = {"local": "retention", "uniform": "retention_uniform", "matched": "multiply_matched",
        "multiply": "multiply", "fixed": "retention_fixed"}
CONFIG = ROOT/"configs/retention/r18.json"


def read(path):
    return json.loads(path.read_text())


def split(names, n):
    if not 0 < n < len(names) or len(names) != len(set(names)):
        raise ValueError("Invalid development split")
    ranked = sorted(range(len(names)), key=lambda i: hashlib.sha256(
        ("retention-v1/"+names[i]).encode()).digest())
    return np.array(sorted(ranked[n:])), np.array(sorted(ranked[:n]))


def criterion(out, y, edge):
    """Boundary-weighted structure loss and two fixed auxiliary losses."""
    x = out["logits"]
    w = 1 + 5*(F.avg_pool2d(y, 31, 1, 15) - y).abs()
    bce = (F.binary_cross_entropy_with_logits(x, y, reduction="none")*w).sum((2, 3))/w.sum((2, 3))
    p = x.sigmoid()
    intersection = (w*p*y).sum((2, 3))
    union = (w*(p+y)).sum((2, 3)) - intersection
    main = (bce + 1 - (intersection+1)/(union+1)).mean()
    aux = out["coarse"]
    coarse = F.binary_cross_entropy_with_logits(aux, F.interpolate(y, aux.shape[-2:], mode="area"))
    texture = out["texture_map"]
    grad = F.mse_loss(texture.sigmoid(), F.interpolate(edge, texture.shape[-2:], mode="bilinear",
                                                     align_corners=False))
    return torch.stack((main, grad, coarse, main+grad+.5*coarse))


def build(cfg, seed, arm, weights):
    local = deepcopy(cfg)
    local["model"]["rapm_mode"] = ARMS[arm]
    set_seed(seed, deterministic=True)
    net = build_model(local)
    net.sem.initialize(weights)
    return net, local


def parameters(net, opt):
    groups = {"head": [], "encoder": [], "controller": []}
    for name, x in net.named_parameters():
        key = "encoder" if name.startswith("sem.encoder.") else "head"
        if name == "rapm.controller":
            key = "controller"
        groups[key].append(x)
    rates = dict(head=opt["lr"], encoder=opt["lr"]*opt["backbone_lr_mult"], controller=opt["control_lr"])
    return [dict(params=v, name=k, base_rate=rates[k], lr=rates[k],
                 weight_decay=0. if k == "controller" else opt["weight_decay"])
            for k, v in groups.items() if v]


def save_state(data, path):
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    tmp.replace(path)


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def common_hash(initial):
    digest = hashlib.sha256()
    for name, v in initial.items():
        if name != "rapm.controller":
            digest.update(name.encode())
            digest.update(v.numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def validate(net, data, indices, device, batch):
    net.eval()
    x, y = data
    errors = []
    for i in range(0, len(indices), batch):
        ix = indices[i:i+batch]
        z = normalize(x[ix], device)
        pred = net(z)["logits"].sigmoid()[:, 0]
        errors.append((pred - torch.from_numpy(y[ix]).to(device)).abs().mean((1, 2)))
    return torch.cat(errors).mean().item()


def first_grad(net):
    norms = {}
    for name, x in net.named_parameters():
        if x.grad is None:
            raise ValueError(f"Missing gradient for {name}")
        k = "controller" if name == "rapm.controller" else block(name)
        norms.setdefault(k, []).append(x.grad.detach().square().sum())
    return {k: torch.stack(v).sum().sqrt().item() for k, v in norms.items()}


def fit(config, arm, seed, state, data, train, val, device, dest, protocol_hash, stop=None):
    dest.mkdir(exist_ok=True, parents=True)
    final = dest/"train.json"
    resume = dest/"resume.pth"
    if final.exists():
        rec = read(final)
        if (rec["arm"], rec["seed"], rec["protocol"]) != (arm, seed, protocol_hash):
            raise ValueError("Wrong run")
        for name, digest in rec["checkpoints"].items():
            if file_hash(dest/name) != digest:
                raise ValueError("Altered checkpoint")
        return
    net, cfg = build(config, seed, arm, state)
    initial, init_hash = initial_state(net)
    opt = cfg["train"]
    n, batch, epochs = len(train), opt["batch_size"], opt["epochs"]
    net.to(device)
    adam = torch.optim.AdamW(parameters(net, opt), foreach=True)
    rec = dict(seed=seed, arm=arm, protocol=protocol_hash, initial=init_hash,
               common=common_hash(initial), parameters=net.n_params(), checkpoints={}, history=[])
    if resume.exists():
        obj = load_state(resume)
        if any(rec[k] != obj["rec"][k] for k in ("seed", "arm", "protocol", "initial", "common")):
            raise ValueError("Incompatible resume file")
        rec = obj["rec"]
        net.load_state_dict(obj["model"])
        adam.load_state_dict(obj["optimizer"])
        del obj
    start = len(rec["history"])
    print("fit", seed, arm, "completed epochs", start, flush=True)
    x, y = data
    for e in range(start, epochs):
        begin = time.monotonic()
        net.train()
        set_seed(seed*10000+e, deterministic=True)
        scale = .5*(1+math.cos(math.pi*e/(epochs-1)))
        floor = opt["lr_min"]/opt["lr"]
        for group in adam.param_groups:
            group["lr"] = group["base_rate"]*(floor+(1-floor)*scale)
        permutation, flips = order(n, seed, e)
        indices = train[permutation]
        digest = hashlib.sha256(indices.tobytes()+flips.tobytes()).hexdigest()
        totals = []
        for i in range(0, n, batch):
            ix, f = indices[i:i+batch], flips[i:i+batch]
            a, b = x[ix], y[ix]
            a[f] = a[f, :, ::-1]
            b[f] = b[f, :, ::-1]
            z = normalize(a, device)
            gt = torch.from_numpy(b).to(device=device, dtype=torch.float32).unsqueeze(1)
            adam.zero_grad(set_to_none=True)
            values = criterion(net(z), gt, net.grad_label(gt))
            values[-1].backward()
            if e == 0 and i == 0:
                rec["gradients"] = first_grad(net)
                if not all(math.isfinite(q) and q > 0 for q in rec["gradients"].values()):
                    raise RuntimeError(f"Invalid gradients {rec['gradients']}")
            adam.step()
            totals.append(values.detach()*len(ix))
        metrics = (torch.stack(totals).sum(0)/n).tolist()
        val_mae = validate(net, data, val, device, batch)
        if not np.isfinite([*metrics, val_mae]).all():
            raise RuntimeError(f"Nonfinite epoch {e+1}")
        controller = getattr(net.rapm, "controller", None)
        row = dict(epoch=e+1, images=n, steps=(e+1)*math.ceil(n/batch), shuffle=digest, val_mae=val_mae,
                   rates={g["name"]: g["lr"] for g in adam.param_groups}, seconds=time.monotonic()-begin,
                   controller=controller.detach().tolist() if controller is not None else None,
                   **dict(zip(("seg", "gradient", "coarse", "loss"), metrics)))
        rec["history"].append(row)
        if e+1 in cfg["study"]["checkpoints"]:
            ckpt = dest/f"epoch_{e+1:02d}.pth"
            save_state(dict(model=net.state_dict(), cfg=cfg, seed=seed, arm=arm, epoch=e+1,
                            protocol=protocol_hash), ckpt)
            rec["checkpoints"][ckpt.name] = file_hash(ckpt)
        if (e+1) % 3 == 0 or stop == e+1:
            save_state(dict(rec=rec, model=net.state_dict(), optimizer=adam.state_dict()), resume)
        save_json(rec, dest/"progress.json")
        print("epoch", seed, arm, e+1, row["steps"], "loss", round(metrics[-1], 5),
              "dev_MAE", round(val_mae, 6), "seconds", round(row["seconds"], 1), flush=True)
        if stop == e+1 and stop < epochs:
            return
    net.cpu()
    rec["delta"] = delta_norm(net, initial)
    if hasattr(net.rapm, "controller"):
        rec["controller_delta"] = (net.rapm.controller.detach()-initial["rapm.controller"]).norm().item()
        if not rec["controller_delta"] > 0:
            raise RuntimeError("Controller did not learn")
    save_json(rec, final)
    if resume.exists():
        resume.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--cfg", type=Path, default=CONFIG)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    cfg = read(args.cfg)
    study = cfg["study"]
    data = read(args.cache/"manifest.json")
    if (set(study["arms"]) != set(ARMS) or len(study["arms"]) != len(ARMS)
            or len(set(study["seeds"])) != len(study["seeds"])
            or study["checkpoints"][-1] != cfg["train"]["epochs"]
            or any(s["side"] != cfg["data"]["size"] for s in data["splits"].values())):
        p.error("Check arm list, seeds, milestones and shared resolution")
    x, y, meta = pixels(args.cache, "Train")
    if meta != data["splits"]["Train"]:
        raise ValueError("Wrong split")
    train, val = split(meta["names"], study["validation"])
    weights = ResNet18_Weights.IMAGENET1K_V1
    state = weights.get_state_dict(check_hash=True, progress=False)
    files = [*sorted((ROOT/"terpnet").glob("*.py")), Path(__file__).resolve(),
             *[ROOT/"experiments"/name for name in ("spatial_train.py", "spatial_data.py", "scale_train.py")]]
    protocol = dict(config=cfg, device=args.device, torch=str(torch.__version__), numpy=np.__version__,
                    data_sha256=file_hash(args.cache/"manifest.json"), train=train.tolist(), val=val.tolist(),
                    weights=file_hash(Path(torch.hub.get_dir())/"checkpoints"/Path(weights.url).name),
                    code={str(f.relative_to(ROOT)): file_hash(f) for f in files})
    runs = args.runs
    runs.mkdir(parents=True, exist_ok=True)
    spec = runs/"protocol.json"
    if spec.exists() and read(spec) != protocol:
        raise ValueError("Incompatible protocol, do not mix runs")
    save_json(protocol, spec)
    fingerprint = file_hash(spec)
    for j, seed in enumerate(study["seeds"]):
        arms = study["arms"]
        off = j % len(arms)
        for arm in arms[off:] + arms[:off]:
            fit(cfg, arm, seed, state, (x, y), train, val, args.device,
                runs/f"seed_{seed}"/arm, fingerprint)
    print("Completed all training runs", flush=True)


if __name__ == "__main__":
    main()
