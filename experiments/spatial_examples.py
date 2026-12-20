"""Export the first three NC4K cases in manifest order, using the original batch."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.scale_train import file_hash
from experiments.spatial_data import pixels
from experiments.spatial_eval import get_model, local_forward
from experiments.spatial_train import normalize
from terpnet.metrics import smeasure


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "cache", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(2)
    manifest = a.cache/"manifest.json"
    if file_hash(manifest) != json.loads((a.runs/"protocol.json").read_text())["data_sha256"]:
        raise ValueError("Invalid manifest")
    images, masks, meta = pixels(a.cache, "NC4K")
    if meta != json.loads(manifest.read_text())["splits"]["NC4K"]:
        raise ValueError("Changed split")
    result = dict(names=meta["names"][:3], reference=masks[:3])
    for arm in ("local", "mean"):
        folder = a.runs/"seed_10"/arm
        model, rec = get_model(folder, a.device)
        info = json.loads((folder/"eval/NC4K.json").read_text())
        if rec["seed"] != 10 or rec["arm"] != arm or rec["sha256"] != info["spec"]["sha256"]:
            raise ValueError("Checkpoint mismatch")
        x = normalize(images[:info["spec"]["batch"]], a.device)
        out = model(x)
        if arm == "local":
            y, insertion = local_forward(model, x, ())
            torch.testing.assert_close(y["model"], out["logits"], rtol=1e-5, atol=1e-5)
            p = F.interpolate(out["coarse"], insertion.shape[-2:], mode="bilinear", align_corners=False)
            result.update(coarse=p[:3, 0].sigmoid().cpu().numpy(), insertion=insertion[:3, 0].cpu().numpy())
        result[arm] = out["logits"][:3, 0].sigmoid().cpu().numpy()
        with (folder/"eval/NC4K_model.csv").open() as f:
            records = list(csv.DictReader(f))
        for i, name in enumerate(result["names"]):
            s = smeasure(result[arm][i], masks[i])
            if name != records[i]["name"] or abs(s-float(records[i]["S_alpha"])) > 1e-5:
                raise ValueError("Example mismatch")
            print(name, arm, s)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(a.out, **result)


if __name__ == "__main__":
    main()
