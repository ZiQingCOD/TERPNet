# TERPNet — reference implementation

PyTorch implementation of **TERPNet: Insertion-Based Reverse Attention for Texture–Semantic Fusion
in Camouflaged Object Detection**.

The model combines a gradient-supervised texture stream with an EfficientNet semantic pyramid through
three modules — a texture-enhancement module (TEM), a reverse-attention positioning module (RAPM) and
a gradient-induced transformation module (GIT) — and decodes with a neighbor-connection decoder (NCD).
The reported configuration has **20.8 M parameters** and requires **11.3 GFLOPs** for a 352×352 input.

```
terpnet/
├── ops.py        Eq. (2)–(8) primitives: reverse attention, channel split, grouped insertion,
│                 periodic rearrangement, grouped nonlinear mapping
├── backbone.py   texture encoder, EfficientNet pyramid, object-level gradient label
├── tem.py        §3.3  TEM: four dilated residual branches with factorized asymmetric kernels
├── rapm.py       §3.4  RAPM: reverse attention + grouped insertion + residual read-out
├── git.py        §3.5  GIT: channel-interleaved grouped fusion, equal-dimensionality residual
├── ncd.py        §3.6  NCD and the coarse head
├── losses.py     §3.7  weighted IoU + weighted BCE + gradient MSE
├── metrics.py    §4.2  MAE, S_alpha, E_phi, F_beta^w (NumPy only)
├── data.py       CAMO / COD10K / NC4K loaders and augmentation
├── engine.py     training, EMA, AMP, cosine schedule, checkpointing
└── terpnet.py    assembly (Fig. 1), TERPNetConfig, switchable options
tools/
├── selftest.py   shape / gradient / metric-invariant checks — no dataset needed
├── train.py      training entry point (--dry runs a synthetic batch)
├── test.py       evaluation on the three benchmarks, one Markdown row per split
├── profile.py    parameters, FLOPs, FPS
└── multi_seed.py mean ± s.d. across seeds, exact Wilcoxon signed-rank test
configs/          the reported configuration, extensions, and ablation variants
docs/             model card and the list of switchable comparisons
```

## Installation

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Requires PyTorch ≥ 2.0. `scipy` is optional and only used for the Euclidean distance transform inside
`F_beta^w`; a NumPy fallback produces identical values.

## Verify the implementation without any data

```bash
python tools/selftest.py          # shapes, gradient flow, metric invariants  -> "OK"
python tools/selftest.py --v2     # optional extensions enabled              -> "OK"
python tools/train.py --cfg configs/terpnet_cod.json --dry
python tools/profile.py --cfg configs/terpnet_cod.json          # 20.81 M params, 11.3 GFLOPs
```

## Train and evaluate

Data layout (the convention used by the public COD releases):

```
data/COD/
├── TrainDataset/{Imgs,GT}/                 # 1,000 CAMO + 3,040 COD10K training images
└── TestDataset/{CAMO,COD10K,NC4K}/{Imgs,GT}/
```

```bash
python tools/train.py --cfg configs/terpnet_cod.json --seed 0 --out runs/s0
python tools/test.py  --cfg configs/terpnet_cod.json --ckpt runs/s0/last.pth \
    --splits CAMO COD10K NC4K --json-out runs/s0/test.json
```

`tools/test.py` prints one row per split:

```
| TERPNet | COD10K | 0.8263 | 0.8998 | 0.7042 | 0.0310 | n=2026 |
```

A fixed held-out slice of the *training* set can be used for checkpoint selection with
`--val-split 0.1`; the test sets are then touched once, after selection.

## Reproducing the tables

See [`REPRODUCE.md`](REPRODUCE.md) for the command behind every table in the paper, and
[`docs/COMPARISONS.md`](docs/COMPARISONS.md) for the switchable comparisons (insertion vs.
multiplication, gradient-label variants, multi-seed evaluation) that the paper lists as open items.

## Metrics

`terpnet/metrics.py` is a dependency-light NumPy implementation whose values agree with
[`py_sod_metrics`](https://github.com/lartpang/PySODMetrics) 1.7.1 to machine precision — maximum
absolute difference 0.0 for S_alpha and E_phi and 1.1e-16 for F_beta^w over twelve randomized
prediction/mask pairs. `tools/_reference_pysodmetrics_1_7_1.py` is the reference code used for that
check and is not part of the evaluation path.

## Citation

```bibtex
@article{li2026terpnet,
  title   = {TERPNet: Insertion-Based Reverse Attention for Texture--Semantic Fusion in
             Camouflaged Object Detection},
  author  = {Li, Chuang and Shi, Dongju and Han, Chunyu},
  journal = {The Visual Computer},
  year    = {2026}
}
```

## Funding

This work was supported by research grants PL2025G035 and 2026-MYBSKY-052.

## License

MIT. See [`LICENSE`](LICENSE).
