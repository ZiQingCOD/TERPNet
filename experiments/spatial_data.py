"""Cache resized RGB and masks only. Every model pass starts from pixels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

from terpnet.data import discover_pairs
from terpnet.splits import filter_training

SIZES = {"Train": 4040, "NC4K": 4121, "COD10K": 2026, "CAMO": 250, "CHAMELEON": 76}


def build(data, cache, train_size, test_size):
    cache.mkdir(exist_ok=True, parents=True)
    if (cache / "manifest.json").exists():
        raise FileExistsError("Use a fresh cache")
    sources = {}
    for key, count in SIZES.items():
        d = data / ("Train" if key == "Train" else "Test/" + key)
        pairs = discover_pairs(str(d / "Imgs"), str(d / "GT"))
        if len(pairs) != count or len({Path(x).name for x, _ in pairs}) != count:
            raise ValueError(f"Invalid {key} split")
        sources[key] = pairs
    sources["Train"], excluded = filter_training(sources["Train"], {k: v for k, v in sources.items() if k != "Train"})
    record = dict(exclusions=excluded, splits={})
    for key, pairs in sources.items():
        n = len(pairs)
        side = train_size if key == "Train" else test_size
        digest = hashlib.sha256()
        dest = cache / key
        dest.mkdir(exist_ok=True)
        names = []
        rgb = np.lib.format.open_memmap(dest / "images.npy", mode="w+", shape=(n, side, side, 3), dtype="uint8")
        gt = np.lib.format.open_memmap(dest / "masks.npy", mode="w+", shape=(n, side, side), dtype="uint8")
        for i, (x, y) in enumerate(pairs):
            for file in (x, y):
                digest.update(hashlib.sha256(Path(file).read_bytes()).digest())
            names.append(Path(x).name)
            with Image.open(x) as im:
                rgb[i] = np.asarray(im.convert("RGB").resize((side, side), Image.Resampling.BILINEAR))
            with Image.open(y) as mask:
                gt[i] = np.asarray(mask.convert("L").resize((side, side), Image.Resampling.NEAREST)) > 127
        rgb.flush()
        gt.flush()
        label = dict(count=n, side=side, sha256=digest.hexdigest(), names=names,
                     rgb=hashlib.sha256(rgb).hexdigest(), mask=hashlib.sha256(gt).hexdigest())
        del rgb, gt
        record["splits"][key] = label
        print(key, n, label["sha256"], flush=True)
        (dest / "split.json").write_text(json.dumps(label, indent=2))
    (cache / "manifest.json").write_text(json.dumps(record, indent=2))


def pixels(cache, split):
    folder = Path(cache) / split
    details = json.loads((folder / "split.json").read_text())
    images, masks = [np.load(folder / f"{k}.npy", mmap_mode="c") for k in ("images", "masks")]
    if (len(images) != details["count"] or len(masks) != len(images)
            or hashlib.sha256(images).hexdigest() != details["rgb"]
            or hashlib.sha256(masks).hexdigest() != details["mask"]):
        raise ValueError(f"Invalid cache for {split}")
    return images, masks, details


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--train-size", default=160, type=int)
    p.add_argument("--test-size", default=224, type=int)
    a = p.parse_args()
    build(a.data, a.cache, a.train_size, a.test_size)
