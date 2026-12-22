"""Exploratory polarity check, added after inspecting the first three corrections."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.boundary_eval import TESTS, file_hash, network, normalize, pixels, read, save_json
from experiments.retention_stats import check, write_csv
from experiments.spatial_metrics import BAND, boundary_f, contour


def classify(name, y, before, after):
    """Counts use a hard threshold. A raised probability need not cross it."""
    g = y.astype(bool)
    a, b = before >= .5, after >= .5
    adds, removes = (~a & b), (a & ~b)
    edge = contour(y)
    region = cv2.dilate(edge, BAND)
    row = dict(name=name, fixed_fn=int((adds & g).sum()), new_fp=int((adds & ~g).sum()),
               fixed_fp=int((removes & ~g).sum()), new_fn=int((removes & g).sum()))
    for k,p in (("off",before),("model",after),("only_add",np.maximum(before,after)),
                ("only_remove",np.minimum(before,after))):
        row[k] = boundary_f(p, edge, region)
    return row


@torch.inference_mode()
def evaluate(net, dataset, batch, device, pool):
    images, masks, meta = dataset
    rows = []
    for i in range(0,len(masks),batch):
        sl = slice(i,i+batch)
        z = net(normalize(images[sl],device))
        delta = z["logits"]-z["base"]
        mass = delta.abs().mean((1,2,3))
        share = (delta.clamp_min(0).mean((1,2,3))/mass.clamp_min(1e-12)).tolist()
        before,after = [z[k][:,0].sigmoid().cpu().numpy() for k in ("base","logits")]
        for row,fraction in zip(pool.map(classify,meta["names"][sl],masks[sl],before,after),share):
            rows.append(dict(row,positive_share=fraction))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","runs","eval","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    proto=args.runs/"protocol.json"
    protocol, digest=read(proto),file_hash(proto)
    check(file_hash(args.cache/"manifest.json")==protocol["data_sha256"],"Manifest")
    cfg=protocol["config"]
    last=cfg["train"]["epochs"]
    data={sp:pixels(args.cache,sp) for sp in TESTS}
    expected=read(args.cache/"manifest.json")["splits"]
    check(all(dataset[2]==expected[k] for k,dataset in data.items()),"Data mismatch")
    totals=[]
    args.out.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for seed in cfg["study"]["seeds"]:
            key=Path(f"seed_{seed}")/"boundary"
            net,sha=network(args.runs/key,last,digest,args.device)
            folder=args.eval/key/f"epoch_{last:02d}"
            for sp,dataset in data.items():
                rec=read(folder/(sp+".json"))
                check(rec["spec"]["sha256"]==sha and rec["spec"]["device"]==args.device,"Checkpoint")
                path=args.out/f"seed_{seed}_{sp}.csv"
                rows=evaluate(net,dataset,rec["spec"]["batch"],args.device,pool)
                for mode in ("model","off"):
                    score=folder/f"{sp}_{mode}.csv"
                    check(file_hash(score)==rec["scores"][mode]["sha256"],score)
                    with score.open() as f:
                        old=list(csv.DictReader(f))
                    check([x["name"]for x in rows]==[x["name"]for x in old],sp)
                    np.testing.assert_allclose([x[mode]for x in rows],
                                               [float(x["boundary_F"])for x in old],atol=1e-7,rtol=0)
                write_csv(path,rows)
                item=dict(seed=seed,split=sp,n=len(rows),sha256=file_hash(path))
                for k in rows[0]:
                    if k!="name":
                        item[k]=float(np.mean([x[k] for x in rows]))
                totals.append(item)
                print(seed,sp,item["positive_share"],item["model"]-item["only_remove"],flush=True)
    write_csv(args.out/"direction.csv",totals)
    save_json(dict(protocol=digest,device=args.device,script=file_hash(Path(__file__)),
                   images=sum(v["n"] for v in totals)),args.out/"audit.json")


if __name__=="__main__":
    main()
