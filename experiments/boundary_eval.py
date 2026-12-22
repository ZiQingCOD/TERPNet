"""Report contour performance and audit location changes on the same signed field."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from experiments.boundary_train import ROOT, read, load_state, normalize, save_json, file_hash
from experiments.retention_eval import jobs
from experiments.spatial_data import pixels
from experiments.spatial_eval import TESTS
from experiments.spatial_metrics import METRICS, contour, per_image, BAND, EPS
from terpnet.boundary import INTERVENTIONS, build, band

SCORES = (*METRICS, "BF1", "BF3", "weighted_F")
SENSITIVITY = SCORES[:-1]
DIAGNOSTICS = ("strength", "mean_B", "sd_B", "mean_abs_D", "mean_abs_change", "uniform_error",
               "shift_error", "in_band", "out_band", "frac_in_band", "band_area", "shift_fallback")
KERNELS = (np.ones((3, 3), np.uint8), np.ones((7, 7), np.uint8))


def network(folder, epoch, spec, device):
    rec = read(folder/"train.json")
    path = folder/f"epoch_{epoch:02d}.pth"
    digest = file_hash(path)
    if digest != rec["checkpoints"][path.name] or spec != rec["protocol"]:
        raise ValueError(f"Checkpoint mismatch in {folder}")
    obj = load_state(path)
    if (obj["seed"], obj["arm"], obj["epoch"], obj["protocol"], obj["cfg"]["condition"]) != (
            rec["seed"], rec["arm"], epoch, spec, rec["arm"]):
        raise ValueError("Wrong checkpoint")
    net = build(obj["cfg"], rec["arm"])
    net.load_state_dict(obj["model"], strict=True)
    if net.n_params() != rec["parameters"]:
        raise ValueError("Parameter count changed")
    return net.to(device).eval(), digest


def tolerance_f(pred_edge, ref, kernel):
    n, m = cv2.countNonZero(pred_edge), cv2.countNonZero(ref)
    if n == 0 or m == 0:
        return float(n == m)
    p = cv2.countNonZero(pred_edge & cv2.dilate(ref, kernel))/n
    r = cv2.countNonZero(ref & cv2.dilate(pred_edge, kernel))/m
    return 2*p*r/(p+r+EPS)


def score_batch(names, truth, maps):
    tables = {k: [] for k in maps}
    for i, (name, y) in enumerate(zip(names, truth)):
        edge = contour(y)
        region = cv2.dilate(edge, BAND)
        for mode, xs in maps.items():
            x = xs[i]
            vals = per_image(x, y, edge, region, mode == "model")
            pred = contour(x >= .5)
            vals[4:4] = [tolerance_f(pred, edge, k) for k in KERNELS]
            tables[mode].append([name, *vals])
    return tables


def diagnostics(z, mask):
    """Absolute logit changes measured after adding to and subtracting the base."""
    d = (z["logits"]-z["base"]).abs()
    edge = z["edge_logits"].sigmoid()
    true = band(mask)
    avg = lambda v: v.mean((2, 3))
    ratio = lambda a, b: a/b.clamp_min(1e-12)
    shift = edge.roll((edge.shape[-2]//2, edge.shape[-1]//2), (-2, -1))
    fallback = (avg(shift*z["signed"].abs()) <= 1e-8).float()
    err = [(avg((z[k]-z["base"]).abs())-avg(d)).abs() for k in ("uniform", "shift")]
    return torch.cat((avg(z["strength"]), avg(edge), edge.std((2, 3), unbiased=False),
                      avg(z["signed"].abs()), avg(d), *err, ratio(avg(d*true), avg(true)),
                      ratio(avg(d*(1-true)), avg(1-true)), ratio(avg(d*true), avg(d)), avg(true),
                      fallback), 1)


def write_table(dest, split, key, names, rows, cols):
    path = dest/(split+"_"+key+".csv")
    tmp = path.with_suffix(".partial")
    if [x[0] for x in rows] != names:
        raise ValueError("Image identifiers changed")
    values = np.asarray([x[1:] for x in rows], dtype=float)
    if values.shape != (len(names), len(cols)) or not np.isfinite(values).all():
        raise ValueError("Nonfinite or missing measurements")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["name", *cols])
        w.writerows(rows)
    tmp.replace(path)
    return dict(n=len(names), sha256=file_hash(path), **dict(zip(cols, values.mean(0).tolist())))


@torch.inference_mode()
def evaluate(net, dataset, dest, sp, batch, device, workers, pool, final, examples):
    images, gt, meta = dataset
    modes = INTERVENTIONS if final and net.arm == "boundary" else ()
    rows = {k: [] for k in ("model", *modes)}
    diag, queue = [], deque()

    def drain():
        for key, values in queue.popleft().result().items():
            rows[key].extend(values)

    for i in range(0, len(gt), batch):
        sl = slice(i, i+batch)
        x = normalize(images[sl], device)
        z = net(x, modes)
        if i == 0 and modes:
            torch.testing.assert_close(z["logits"], net(x)["logits"], rtol=1e-5, atol=1e-5)
        pred = {k: z["logits" if k == "model" else k][:, 0].sigmoid().cpu().numpy() for k in rows}
        if modes:
            y = torch.from_numpy(gt[sl]).to(device=device, dtype=torch.float32).unsqueeze(1)
            vals = diagnostics(z, y).cpu().tolist()
            diag.extend([[name, *row] for name, row in zip(meta["names"][sl], vals)])
            if i == 0 and examples:
                arr = lambda v: v[:3, 0].cpu().numpy()
                np.savez_compressed(dest/"examples.npz", names=meta["names"][:3], truth=gt[:3],
                                    edge=arr(z["edge_logits"].sigmoid()), change=arr(z["logits"]-z["base"]),
                                    **{k: v[:3] for k, v in pred.items()})
        if len(queue) >= 2*workers:
            drain()
        queue.append(pool.submit(score_batch, meta["names"][sl], gt[sl], pred))
    while queue:
        drain()
    results = {k: write_table(dest, sp, k, meta["names"], v, SCORES if k == "model" else SENSITIVITY)
               for k, v in rows.items()}
    if modes:
        results["diagnostics"] = write_table(dest, sp, "diagnostics", meta["names"], diag, DIAGNOSTICS)
    return results


def check_result(dest, sp, old, spec):
    if old["spec"] != spec:
        raise ValueError("Incompatible evaluation settings")
    for name, row in old["scores"].items():
        if file_hash(dest/f"{sp}_{name}.csv") != row["sha256"]:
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
    source = [Path(__file__).resolve(), ROOT/"experiments/retention_eval.py", ROOT/"experiments/spatial_metrics.py", ROOT/"experiments/spatial_eval.py"]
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
                scores = evaluate(net, data[sp], dest, sp, args.batch, args.device, args.workers, pool,
                                         final=epoch == cfg["train"]["epochs"], examples=sp == "NC4K" and seed == cfg["study"]["seeds"][0])
                save_json(dict(spec=spec, scores=scores), path)
                print("evaluated", seed, arm, epoch, sp, round(time.monotonic()-start, 2), flush=True)
            del net
    print("Completed all evaluations", flush=True)


if __name__ == "__main__":
    main()
