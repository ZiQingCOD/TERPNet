"""Rescore archived ESCNet PNG predictions as a separate, map-only reference."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from experiments.retention_train import file_hash, read, save_json
from experiments.spatial_data import pixels
from experiments.spatial_eval import write_scores
from experiments.spatial_metrics import score_batch
from experiments.spatial_stats import check_table, SCORES

SOURCE = "https://github.com/suy9/ESCNet/tree/b80bb3004a2ea45dcaf7314445cfbf57cf827fe4"
SHA256 = "f00eece649d4a0d66b66dc8b4d24fc35332f1aecb1aad2555011f84eab7bdd2c"


def score(archive, split, cache, out):
    _, masks, meta = pixels(cache, split)
    if meta != read(cache/"manifest.json")["splits"][split] or meta["side"] != 224:
        raise ValueError("Unexpected test cache")
    entries = [k for k in archive.namelist() if k.startswith("Preds/"+split+"/") and k.endswith(".png")]
    index = {Path(k).stem: k for k in entries}
    names = meta["names"]
    if (len(index) != len(entries) or len(entries) != len(names) or
            set(index) != {Path(k).stem for k in names}):
        raise ValueError("Unmatched prediction identifiers")
    rows = []
    for i, name in enumerate(names):
        raw = archive.read(index[Path(name).stem])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None or img.dtype != np.uint8 or img.ndim != 2:
            raise ValueError("Expected a single-channel 8-bit prediction")
        x = cv2.resize(img.astype(np.float32)/255, (224, 224), interpolation=cv2.INTER_LINEAR)
        rows.extend(score_batch(([name], masks[i:i+1], {"model": [x]}, None))["model"])
    result = write_scores(out, split, {"model": rows}, False)["model"]
    check_table(out/(split+"_model.csv"), names, result, SCORES)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "cache", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    a = p.parse_args()
    if file_hash(a.archive) != SHA256:
        raise ValueError("The archive differs from the evaluated release")
    a.out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    report = dict(source=SOURCE, archive=SHA256, manifest=file_hash(a.cache/"manifest.json"),
                  cv2=cv2.__version__, code=file_hash(Path(__file__)), scores={})
    with ZipFile(a.archive) as z:
        for split in ("CAMO", "COD10K", "NC4K"):
            result = score(z, split, a.cache, a.out)
            print(split, result, flush=True)
            report["scores"][split] = result
    save_json(report, a.out/"ESCNet.json")


if __name__ == "__main__":
    main()
