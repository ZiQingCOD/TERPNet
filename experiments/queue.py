"""Plan or run seed-paired end-to-end comparisons of the released implementation.

Use --list first. The default is the 60-epoch local training recipe. Select
--cfg configs/terpnet_cod.json for the larger 100-epoch schedule. Both train
the custom encoder from scratch unless a compatible state dict is supplied.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "main": ("main_b4", {}),
    "rapm": ("rapm_only", {"use_tem": False, "use_git": False}),
    "gate": ("gate_matched", {"rapm_mode": "multiply_matched"}),
    "order": ("contiguous", {"git_interleave": False}),
    "tem_rapm": ("tem_rapm", {"use_git": False}),
    "rapm_git": ("rapm_git", {"use_tem": False}),
    "op": ("op_multiply", {"rapm_mode": "multiply"}),
    "fus": ("op_plainfus", {"use_git": False}),
}
PAIRED = list(VARIANTS)[:6]
SCALE = {"adaptive": "scale_adaptive", "fixed": "scale_fixed",
         "insert_aux": "insert", "gate_aux": "multiply_matched"}

SPLITS = ("CAMO", "COD10K", "NC4K")


def jobs(groups, seeds):
    if "prof" in groups:
        yield "prof_b4", 0, {}
    for seed in seeds:
        for key in groups:
            if key in SCALE:
                yield f"scale_{key}_s{seed}", seed, {
                    "model": {"rapm_mode": SCALE[key], "use_tem": True, "use_rapm": True,
                              "use_git": True, "git_interleave": True},
                    "train": {"coarse_weight": 0.5}}
            elif key in VARIANTS:
                stem, options = VARIANTS[key]
                yield f"{stem}_s{seed}", seed, {"model": options}
    if "thr" in groups:
        for label, edits in [("03", {"model": {"grad_thr": 0.3}}),
                             ("07", {"model": {"grad_thr": 0.7}}),
                             ("prewitt", {"model": {"grad_kernel": "prewitt"}}),
                             ("nograd", {"train": {"grad_weight": 0.0}})]:
            yield "thr_" + label, 0, edits


def make_cfg(args, edits):
    cfg = json.loads(args.cfg.read_text())
    if args.data:
        cfg["data"] = {k: v for k, v in cfg["data"].items()
                       if k not in ("train_imgs", "train_gts", "test_splits", "test_imgs", "test_gts")}
        cfg["data"]["root"] = str(args.data.resolve())
    cfg["data"]["exclude_duplicates"] = list(SPLITS)
    cfg["train"]["paired_init"] = True
    if args.backbone_weights:
        cfg["train"]["backbone_weights"] = str(args.backbone_weights.resolve())
    for key, values in edits.items():
        cfg[key].update(values)
    return cfg


def run(args, name, seed, edits):
    cfg = make_cfg(args, edits)
    folder = args.out / "runs" / name
    target = args.out / "results" / f"{name}.json"
    spec = folder / "config.json"
    if spec.exists() and json.loads(spec.read_text()) != cfg:
        raise ValueError(f"Configuration mismatch for {name}. Use a new --out directory.")
    if target.exists():
        if not spec.exists():
            raise ValueError(f"Cannot verify historical result {name}. Use a new --out directory.")
        json.loads(target.read_text())
        print(f"[skip] {name}")
        return
    folder.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    spec.write_text(json.dumps(cfg, indent=2) + "\n")
    common = ["--cfg", str(spec), "--device", args.device]
    tmp = target.with_suffix(".tmp")
    if name == "prof_b4":
        cmds = [["tools/profile.py", *common, "--json-out", str(tmp)]]
    else:
        cmds = [
            ["tools/train.py", *common, "--seed", str(seed), "--out", str(folder),
             "--deterministic", "--resume"],
            ["tools/test.py", *common, "--ckpt", str(folder / "last.pth"),
             "--splits", *SPLITS, "--json-out", str(tmp)],
        ]
    for cmd in cmds:
        subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, check=True)
    json.loads(tmp.read_text())
    tmp.replace(target)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true")
    action.add_argument("--run", action="store_true")
    ap.add_argument("--cfg", type=Path, default=ROOT / "experiments/config_b4.json")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/end_to_end")
    ap.add_argument("--backbone-weights", type=Path)
    ap.add_argument("--only", nargs="+", choices=[*VARIANTS, *SCALE, "prof", "thr"], default=PAIRED)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(8)))
    args = ap.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.only)) != len(args.only):
        ap.error("Duplicate seeds or groups")
    args.out = args.out.resolve()
    selected = list(jobs(args.only, args.seeds))
    print(f"{len(selected)} jobs. Outputs under {args.out}", flush=True)
    for name, seed, edits in selected:
        print(name, seed, edits, flush=True)
        if args.run:
            run(args, name, seed, edits)


if __name__ == "__main__":
    main()
