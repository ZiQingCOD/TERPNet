"""Exploratory test of conditioning at the fitted controller's development mean."""
import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.paired_stats import contrast
from experiments.retention_eval import forward, network, TRACE
from experiments.retention_stats import check, write_csv
from experiments.retention_train import normalize, read, file_hash, save_json, ROOT
from experiments.spatial_data import pixels
from experiments.spatial_eval import write_scores
from experiments.spatial_metrics import score_batch
from experiments.spatial_stats import SCORES, check_table


@torch.inference_mode()
def calibration(net, images, val, batch, device):
    """No mask values or test examples enter the strength estimate."""
    strengths = []
    for i in range(0, len(val), batch):
        x = normalize(images[val[i:i+batch]], device)
        _, details, _ = forward(net, x, ())
        strengths.extend(details["model"][:, 0, TRACE.index("strength")].tolist())
    s = float(np.mean(strengths))
    check(len(strengths) == len(val) and 0 < s < 1, "Invalid calibration")
    return s


@torch.inference_mode()
def hold(net, value):
    """Apply to a fresh, in-memory copy only. Keep residual projection enabled."""
    theta = net.rapm.controller
    theta.zero_()
    theta[0] = math.log(value/(1-value))


@torch.inference_mode()
def measure(net, dataset, batch, device, folder, s, pool):
    images, gt, meta = dataset
    jobs = []
    for i in range(0, len(images), batch):
        sl = slice(i, i+batch)
        x = normalize(images[sl], device)
        if i == 0:
            _, obs, _ = forward(net, x, ())
            t = obs["model"][:, :, TRACE.index("strength")]
            torch.testing.assert_close(t, torch.full_like(t, s), atol=1e-6, rtol=0)
        pred = net(x)["logits"][:, 0].sigmoid().cpu().numpy()
        jobs.append(pool.submit(score_batch, (meta["names"][sl], gt[sl], {"model": pred}, None)))
        if len(jobs) >= 6:
            jobs[-6].result()
    rows = [r for j in jobs for r in j.result()["model"]]
    results = write_scores(folder, "NC4K", {"model": rows}, False)["model"]
    check_table(folder/"NC4K_model.csv", meta["names"], results, SCORES)
    return results


def run(a):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    proto = a.runs/"protocol.json"
    p, spec = read(proto), file_hash(proto)
    check(file_hash(a.cache/"manifest.json") == p["data_sha256"], "Cache mismatch")
    check(all(file_hash(ROOT/k) == v for k, v in p["code"].items()), "Training source mismatch")
    train, test = pixels(a.cache, "Train"), pixels(a.cache, "NC4K")
    info = read(a.cache/"manifest.json")["splits"]
    check(train[2] == info["Train"] and test[2] == info["NC4K"], "Split mismatch")
    epoch, seeds = p["config"]["train"]["epochs"], p["config"]["study"]["seeds"]
    result = dict(protocol=spec, script=file_hash(Path(__file__)), device=a.device, batch=a.batch,
                  torch=str(torch.__version__), cv2=cv2.__version__, calibrated_minus_intact={})
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for arm in ("local", "uniform"):
            for seed in seeds:
                key = Path(f"seed_{seed}")/arm
                src = a.eval/key/f"epoch_{epoch:02d}"
                rec = read(src/"NC4K.json")
                net, sha = network(a.runs/key, epoch, spec, a.device)
                check(rec["spec"]["sha256"] == sha and rec["spec"]["batch"] == a.batch
                      and rec["spec"]["device"] == a.device, "Incompatible reference")
                before = check_table(src/"NC4K_model.csv", test[2]["names"], rec["scores"]["model"], SCORES)
                path = src/"NC4K_model_moments.npz"
                check(file_hash(path) == rec["moments"]["model"]["sha256"], "Invalid reference strength")
                with np.load(path) as z:
                    check(list(z["names"]) == test[2]["names"] and tuple(z["columns"]) == TRACE, "Names")
                    values = z["data"][:, 0, TRACE.index("strength")].astype(float)
                s = calibration(net, train[0], p["val"], a.batch, a.device)
                hold(net, s)
                dest = a.out/key
                dest.mkdir(parents=True, exist_ok=True)
                after = measure(net, test, a.batch, a.device, dest, s, pool)
                row = dict(seed=seed, arm=arm, checkpoint=sha, sha256=after["sha256"], development=s,
                           test_mean=float(values.mean()), test_sd=float(values.std(ddof=1)),
                           q05=float(np.quantile(values, .05)), q95=float(np.quantile(values, .95)))
                for k in SCORES:
                    row[k] = after[k]
                    row["diff_"+k] = after[k]-before[k]
                rows.append(row)
                print(seed, arm, s, row["diff_S_alpha"], flush=True)
                del net
            result["calibrated_minus_intact"][arm] = {
                k: contrast(np.array([v["diff_"+k] for v in rows if v["arm"] == arm])) for k in SCORES}
    write_csv(a.out/"calibration.csv", rows)
    save_json(result, a.out/"statistics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "eval", "cache", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=24)
    run(parser.parse_args())
