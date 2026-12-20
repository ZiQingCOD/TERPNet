"""Evaluate predeclared retention milestones, including same-input moment checks."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from experiments.retention_train import ARMS, ROOT, file_hash, read, load_state, normalize, save_json
from experiments.spatial_data import pixels
from experiments.spatial_eval import TESTS, write_scores
from experiments.spatial_metrics import score_batch
from terpnet import build_model
from terpnet.retention import INTERVENTIONS, avg, RetentionStream

TRACE = ("strength", "A", "gain", "retained", "input_mass", "spatial_sd", "A_error",
         "gain_error", "mass_error", "min_A", "max_A", "change")


def network(folder, epoch, spec, device):
    record = read(folder/"train.json")
    path = folder/f"epoch_{epoch:02d}.pth"
    digest = file_hash(path)
    if digest != record["checkpoints"][path.name] or spec != record["protocol"]:
        raise ValueError(f"Checkpoint mismatch in {folder}")
    obj = load_state(path)
    mode = obj["cfg"]["model"]["rapm_mode"]
    if (obj["seed"], obj["arm"], obj["epoch"], obj["protocol"], mode) != (
            record["seed"], record["arm"], epoch, spec, ARMS[record["arm"]]):
        raise ValueError("Checkpoint configuration mismatch")
    net = build_model(obj["cfg"])
    net.load_state_dict(obj["model"], strict=True)
    if net.n_params() != record["parameters"]:
        raise ValueError("Parameter mismatch")
    return net.to(device).eval(), digest


def moments(trace, reference):
    """Compare with a uniform rate on this stage's own incoming X, not a different fit."""
    values = []
    for (p, h, s, a), (_, _, _, base) in zip(trace, reference):
        g = 1-p+p*a
        uniform = 1-p+p*s
        values.append(torch.cat([s, avg(a), avg(g), avg(h*g), avg(h),
                                 avg((a-avg(a)).square()).sqrt(), (avg(a)-s).abs(),
                                 avg(g-uniform).abs(), avg(h*(g-uniform)).abs(),
                                 a.amin((-2, -1), keepdim=True), a.amax((-2, -1), keepdim=True),
                                 avg((a-base).abs())], 1).flatten(1))
    return torch.stack(values, 1)


def forward(net, x, modes):
    if net.training:
        raise ValueError("Expected eval mode")
    if not isinstance(net.rapm, RetentionStream):
        if modes:
            raise ValueError("No spatial interventions on pure multiplication")
        return {"model": net(x)["logits"]}, {}, {}
    sem = net.sem(x)
    t = net.tem(net.texture(net.wavelet(x)))
    z = net.coarse(*sem)
    outputs, details, maps = {}, {}, {}
    base = []
    for mode in ("model", *modes):
        obs = []
        cg, _, _ = net.rapm(t, z, None if mode == "model" else mode, obs)
        if mode == "model":
            base = obs
        logits, _ = net.ncd(*(net.drop(y) for y in net.git(cg, sem)))
        outputs[mode] = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        details[mode] = moments(obs, base)
        maps[mode] = obs[0][-1]
    maps["P"] = base[0][0]
    return outputs, details, maps


def write_traces(folder, split, names, rows):
    info = {}
    for name, arrays in rows.items():
        x = np.concatenate(arrays, 0).astype(float)
        if x.shape != (len(names), 3, len(TRACE)) or not np.isfinite(x).all():
            raise ValueError("Invalid trace size or values")
        path = folder/f"{split}_{name}_moments.npz"
        np.savez_compressed(path, names=names, columns=TRACE, data=x.astype(np.float32))
        item = info[name] = dict(sha256=file_hash(path), mean=dict(zip(TRACE, x.mean((0, 1)).tolist())),
                                 maxima=dict(zip(TRACE, x.max((0, 1)).tolist())),
                                 min_A=float(x[:, :, TRACE.index("min_A")].min()))
        item["passes"] = (item["min_A"] >= -1e-6 and item["maxima"]["max_A"] <= 1+1e-6 and
                          max(item["maxima"][key] for key in ("A_error", "gain_error", "mass_error")) < 1e-4)
    return info


@torch.inference_mode()
def evaluate(net, dataset, dest, sp, batch, device, workers, pool, examples=False):
    images, gt, meta = dataset
    modes = INTERVENTIONS if net.cfg.rapm_mode == "retention" and sp == "NC4K" else ()
    rows = {k: [] for k in ("model", *modes)}
    traces, queue = {}, deque()

    def collect():
        for k, data in queue.popleft().result().items():
            rows[k].extend(data)

    for i in range(0, len(gt), batch):
        sl = slice(i, i+batch)
        x = normalize(images[sl], device)
        out, obs, maps = forward(net, x, modes)
        if i == 0:
            torch.testing.assert_close(out["model"], net(x)["logits"], rtol=1e-5, atol=1e-5)
        pred = {k: v[:, 0].sigmoid().cpu().numpy() for k, v in out.items()}
        if i == 0 and examples:
            extras = {f"map_{k}": v[:3, 0].cpu().numpy() for k, v in maps.items()}
            np.savez_compressed(dest/"examples.npz", reference=gt[:3], names=meta["names"][:3],
                                **{k: v[:3] for k, v in pred.items()}, **extras)
        if obs:
            packed = torch.stack(list(obs.values())).cpu().numpy()
            for k, data in zip(obs, packed):
                traces.setdefault(k, []).append(data)
        if len(queue) >= workers*2:
            collect()
        queue.append(pool.submit(score_batch, (meta["names"][sl], gt[sl], pred, None)))
    while queue:
        collect()
    if any([v[0] for v in table] != meta["names"] for table in rows.values()):
        raise ValueError("Missing or reordered samples")
    return write_scores(dest, sp, rows, False), write_traces(dest, sp, meta["names"], traces)


def jobs(cfg):
    study = cfg["study"]
    for j, seed in enumerate(study["seeds"]):
        arms = study["arms"]
        off = j % len(arms)
        for arm in arms[off:] + arms[:off]:
            for epoch in study["checkpoints"]:
                yield seed, arm, epoch, TESTS if epoch == cfg["train"]["epochs"] else ("NC4K",)


def check_result(dest, sp, old, spec):
    if old["spec"] != spec:
        raise ValueError("Incompatible evaluation settings")
    for key, suffix in (("scores", ".csv"), ("moments", "_moments.npz")):
        for name, row in old[key].items():
            if file_hash(dest/f"{sp}_{name}{suffix}") != row["sha256"]:
                raise ValueError("Evaluation output changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--wait", type=int, default=0, help="Seconds to wait per incomplete training run")
    args = p.parse_args()
    if args.workers < 1 or args.batch < 3:
        p.error("Need positive worker count and batch >=3")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    protocol = read(args.runs/"protocol.json")
    spec_id = file_hash(args.runs/"protocol.json")
    cfg = protocol["config"]
    if any(file_hash(ROOT/k) != digest for k, digest in protocol["code"].items()):
        raise ValueError("Training code mismatch")
    if file_hash(args.cache/"manifest.json") != protocol["data_sha256"]:
        raise ValueError("Manifest mismatch")
    split = read(args.cache/"manifest.json")["splits"]
    data = {sp: pixels(args.cache, sp) for sp in TESTS}
    if any(v[2] != split[k] or v[2]["side"] != cfg["data"]["size"] for k, v in data.items()):
        raise ValueError("Split or resolution mismatch")
    source = [Path(__file__).resolve(), ROOT/"experiments/spatial_metrics.py", ROOT/"experiments/spatial_eval.py"]
    extra = {str(q.relative_to(ROOT)): file_hash(q) for q in source}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed, arm, epoch, splits in jobs(cfg):
            key = Path(f"seed_{seed}")/arm
            folder = args.runs/key
            dest = args.out/key/f"epoch_{epoch:02d}"
            start = time.monotonic()
            while not (folder/"train.json").exists() and time.monotonic()-start < args.wait:
                time.sleep(10)
            if not (folder/"train.json").exists():
                raise FileNotFoundError(f"Run unfinished {folder}")
            rec = read(folder/"train.json")
            if (seed, arm) != (rec["seed"], rec["arm"]):
                raise ValueError("Mislabeled model")
            net, digest = network(folder, epoch, spec_id, args.device)
            spec = dict(protocol=spec_id, source=extra, device=args.device, batch=args.batch, seed=seed,
                        arm=arm, epoch=epoch, sha256=digest, torch=str(torch.__version__), cv2=cv2.__version__)
            dest.mkdir(parents=True, exist_ok=True)
            for sp in splits:
                path = dest/f"{sp}.json"
                if path.exists():
                    check_result(dest, sp, read(path), spec)
                    continue
                start = time.monotonic()
                scores, trace = evaluate(net, data[sp], dest, sp, args.batch, args.device, args.workers, pool,
                                         examples=sp == "NC4K" and seed == cfg["study"]["seeds"][0])
                save_json(dict(spec=spec, scores=scores, moments=trace), path)
                print("evaluated", seed, arm, epoch, sp, round(time.monotonic()-start, 2), flush=True)
            del net
    print("Completed all evaluations", flush=True)


if __name__ == "__main__":
    main()
