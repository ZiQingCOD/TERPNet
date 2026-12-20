"""Cache fixed ImageNet features for the paired *head-only* diagnostic.

Run as python -m experiments.cache_features. No COD model weights are used.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from torchvision import __version__ as tv_version
from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4
from terpnet.data import CODList, discover_pairs
from terpnet.splits import filter_training


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--extra-tests", action="store_true",
                    help="Also cache NC4K and CHAMELEON, excluding their repeats from training")
    ap.add_argument("--reuse", type=Path, help="Reuse an existing verified base cache by copying its files")
    args = ap.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "manifest.json").exists():
        raise FileExistsError("Use an empty cache path")
    weights = EfficientNet_B4_Weights.IMAGENET1K_V1
    net = efficientnet_b4(weights=weights).features[:8].eval().to(args.device)
    info = dict(torch=str(torch.__version__), torchvision=str(tv_version),
                device=args.device, weights=weights.url, size=224, splits={})
    sources = {}
    splits = [("Train", 4040), ("COD10K", 2026), ("CAMO", 250)]
    if args.extra_tests:
        splits.extend([("NC4K", 4121), ("CHAMELEON", 76)])
    old = None
    if args.reuse:
        old = json.loads((args.reuse / "manifest.json").read_text())
        if any(old[k] != info[k] for k in ("torch", "torchvision", "weights", "size", "device")):
            raise ValueError("Incompatible source cache")
    for name, count in splits:
        folder = args.data / ("Train" if name == "Train" else "Test/" + name)
        pairs = discover_pairs(str(folder / "Imgs"), str(folder / "GT"))
        if len(pairs) != count:
            raise ValueError(f"Expected {count} pairs in {name}, found {len(pairs)}")
        ids = [Path(p).stem for p, _ in pairs]
        if len(set(ids)) != count:
            raise ValueError(f"Repeated sample ID in {name}")
        sources[name] = pairs
    _, info["exclusions"] = filter_training(
        sources["Train"], {k: v for k, v in sources.items() if k != "Train"})
    for name, pairs in sources.items():
        count = len(pairs)
        digest = sha256()
        for im, mask in pairs:
            for p in (im, mask):
                digest.update(sha256(Path(p).read_bytes()).digest())
        data = DataLoader(CODList(pairs, size=224), batch_size=args.batch,
                          num_workers=args.workers, shuffle=False)
        dest = args.out / name
        dest.mkdir(exist_ok=True)
        if old and name in old["splits"]:
            import shutil
            meta = dict(count=count, batches=len(data), sha256=digest.hexdigest())
            if meta != old["splits"][name]:
                raise ValueError(f"Source data differ for {name}")
            names = []
            for i in range(len(data)):
                source = args.reuse / name / f"{i:04d}.pt"
                names.extend(torch.load(source, weights_only=True, map_location="cpu")["names"])
                shutil.copyfile(source, dest / source.name)
            if names != [Path(ip).name for ip, _ in pairs]:
                raise ValueError(f"Source cache order differs for {name}")
            info["splits"][name] = meta
            continue
        start = time.monotonic()
        for i, (x, y, names) in enumerate(data):
            x = x.to(args.device)
            levels = []
            for j, layer in enumerate(net):
                x = layer(x)
                if j in (2, 3, 5, 7):
                    out = torch.nn.functional.avg_pool2d(x, 2) if j == 2 else x
                    levels.append(out.half().cpu())
            torch.save(dict(features=levels, mask=y.byte(), names=names), dest / f"{i:04d}.pt")
            if i % 25 == 0 or i + 1 == len(data):
                print(name, i + 1, "/", len(data), round(time.monotonic()-start, 1),
                      [tuple(v.shape[1:]) for v in levels], flush=True)
        info["splits"][name] = dict(count=count, batches=len(data), sha256=digest.hexdigest())
    (args.out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
