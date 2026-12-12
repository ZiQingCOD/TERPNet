#!/usr/bin/env python3
"""Resumable experiment queue for the four open items.

Each job trains one configuration for one seed, evaluates it on CAMO / COD10K / NC4K
and writes ``<out>/<job>.json``. Finished jobs are skipped, so the queue can be
interrupted (Ctrl-C, sleep, reboot) and restarted with the same command.

    python experiments/queue.py --list                 # show the plan and cost
    python experiments/queue.py --run                  # run everything not yet done
    python experiments/queue.py --run --only op        # run one group

Groups
    main   three seeds of the reported configuration      (item 2: mean +- s.d.)
    op     multiplicative-gate variant, three seeds       (item 1: operator)
    thr    gradient-label variants, one seed each         (item 3: sensitivity)
    prof   parameters / FLOPs / FPS                       (item 4: cost)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable

# --------------------------------------------------------------------------- #
# measured on this machine (M1 Pro, MPS, 352^2, batch 8): 0.60 s/iteration
# -> 505 iterations/epoch -> 5.0 min/epoch -> ~5 h for 60 epochs
HOURS_PER_RUN = 5.0
# --------------------------------------------------------------------------- #

JOBS = [
    # name,               group,  config,                          seed, overrides
    ("prof_b4",           "prof", "experiments/config_b4.json",     0, None),
    ("main_b4_s0",        "main", "experiments/config_b4.json",     0, None),
    ("op_multiply_s0",    "op",   "experiments/config_b4.json",     0, {"model": {"rapm_mode": "multiply"}}),
    ("main_b4_s1",        "main", "experiments/config_b4.json",     1, None),
    ("op_multiply_s1",    "op",   "experiments/config_b4.json",     1, {"model": {"rapm_mode": "multiply"}}),
    ("main_b4_s2",        "main", "experiments/config_b4.json",     2, None),
    ("op_multiply_s2",    "op",   "experiments/config_b4.json",     2, {"model": {"rapm_mode": "multiply"}}),
    ("op_plainfus_s0",    "fus",  "experiments/config_b4.json",     0, {"model": {"use_git": False}}),
    ("op_plainfus_s1",    "fus",  "experiments/config_b4.json",     1, {"model": {"use_git": False}}),
    ("thr_03",            "thr",  "experiments/config_b4.json",     0, {"model": {"grad_thr": 0.3}}),
    ("thr_07",            "thr",  "experiments/config_b4.json",     0, {"model": {"grad_thr": 0.7}}),
    ("thr_prewitt",       "thr",  "experiments/config_b4.json",     0, {"model": {"grad_kernel": "prewitt"}}),
    ("thr_nograd",        "thr",  "experiments/config_b4.json",     0, {"train": {"grad_weight": 0.0}}),
]


def depth_merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            depth_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def make_cfg(job):
    name, group, cfg_path, seed, over = job
    cfg = json.load(open(os.path.join(ROOT, cfg_path)))
    if over:
        depth_merge(cfg, over)
    cfg.setdefault("data", {})["workers"] = 4
    return cfg


def done(name):
    return os.path.exists(os.path.join(HERE, "results", f"{name}.json"))


def run_profile(name, cfg):
    out = subprocess.run([PY, "tools/profile.py", "--cfg", "experiments/config_b4.json",
                          "--size", "352", "--device", "mps", "--iters", "20",
                          "--json-out", os.path.join(HERE, "results", f"{name}.json")],
                         cwd=ROOT, capture_output=True, text=True)
    print(out.stdout[-2000:] or out.stderr[-2000:])


def run_train(name, cfg, seed):
    run_dir = os.path.join(HERE, "runs", name)
    os.makedirs(run_dir, exist_ok=True)
    cfg_path = os.path.join(run_dir, "config.json")
    json.dump(cfg, open(cfg_path, "w"), indent=2)
    env = dict(os.environ)
    cmds = [
        [PY, "-u", "tools/train.py", "--cfg", cfg_path, "--seed", str(seed),
         "--out", run_dir, "--epochs", str(cfg["train"]["epochs"]), "--device", "mps",
         "--resume"],
        [PY, "-u", "tools/test.py", "--cfg", cfg_path,
         "--ckpt", os.path.join(run_dir, "last.pth"), "--device", "mps",
         "--splits", "CAMO", "COD10K", "NC4K",
         "--json-out", os.path.join(HERE, "results", f"{name}.json")],
    ]
    for c in cmds:
        p = subprocess.run(c, cwd=ROOT, env=env)
        if p.returncode != 0:
            raise RuntimeError(f"{name}: command failed: {' '.join(c[:3])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()

    todo = [j for j in JOBS if (a.only is None or j[1] in a.only)]
    if a.list or not a.run:
        print(f"{'job':18s} {'group':5s} {'hours':>6s}  done")
        for j in JOBS:
            print(f"{j[0]:18s} {j[1]:5s} {HOURS_PER_RUN:6.1f}  {done(j[0])}")
        left = [j for j in todo if not done(j[0]) and j[1] != "prof"]
        print(f"\nremaining in selection: {len(left)} runs ~ {len(left)*HOURS_PER_RUN:.0f} h")
        return

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    t_start = time.time()
    for name, group, cfg_path, seed, _ in todo:
        if done(name):
            print(f"[skip] {name}")
            continue
        cfg = make_cfg((name, group, cfg_path, seed, None))
        print(f"[{time.strftime('%H:%M:%S')}] >>> {name} ({group})", flush=True)
        t0 = time.time()
        try:
            if group == "prof":
                run_profile(name, cfg)
            else:
                run_train(name, cfg, seed)
        except Exception as e:
            print(f"[FAIL] {name}: {e}", flush=True)
            continue
        print(f"[{time.strftime('%H:%M:%S')}] <<< {name} done in "
              f"{(time.time()-t0)/3600:.2f} h", flush=True)
    print(f"queue finished in {(time.time()-t_start)/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
