# Reproducing the tables of the paper

Every command assumes the working directory is the repository root and that the data are in
`data/COD/` as described in `README.md`. `$S` is a seed; the paper reports a single run (seed 0).

---

## Table 1 — CAMO-Test

```bash
python tools/train.py --cfg configs/terpnet_cod.json --seed 0 --out runs/s0
python tools/test.py  --cfg configs/terpnet_cod.json --ckpt runs/s0/last.pth --splits CAMO
```

## Table 2 — COD10K-Test

```bash
python tools/test.py --cfg configs/terpnet_cod.json --ckpt runs/s0/last.pth --splits COD10K
```

## Table 3 — NC4K-Test

```bash
python tools/test.py --cfg configs/terpnet_cod.json --ckpt runs/s0/last.pth --splits NC4K
```

All three in one call:

```bash
python tools/test.py --cfg configs/terpnet_cod.json --ckpt runs/s0/last.pth \
    --splits CAMO COD10K NC4K --json-out runs/s0/test.json
```

Only the TERPNet rows are produced by this repository. Rows for the compared methods are quoted from
their original publications and are not re-trained here.

## Table 4 — who holds each cell, by block

No command: Table 4 is a re-grouping of Tables 1–3 and can be checked by inspection.

## Table 5 — parameters, FLOPs and input size

```bash
python tools/profile.py --cfg configs/terpnet_cod.json --size 352
```

Expected: `20.81 M`, `11.3 GFLOPs`. FLOPs are counted with forward hooks on `Conv2d`/`Linear`
(MACs × 2), batch 1, square 352×352 input.

## Table 6 — parameter and arithmetic distribution

```bash
python tools/profile.py --cfg configs/terpnet_cod.json --breakdown
```

Expected (352², batch 1): the semantic backbone holds 90.3 % of the parameters but 43.4 % of the
arithmetic, while the texture encoder and TEM together hold 1.3 % of the parameters and 38.7 % of the
arithmetic. The same command at other sizes shows the resolution dependence quoted in the notes to
Table 5:

```bash
for s in 352 473 520; do python tools/profile.py --cfg configs/terpnet_cod.json --size $s; done
``` FPS is deliberately not reported in the paper because
cross-paper values are not comparable; measure it locally with

```bash
python tools/profile.py --cfg configs/terpnet_cod.json --device cuda --iters 100
```

## Table 6 and Tables A1/A2 — ablation

Seven ready-made configurations, one per row of the table:

| Variant | Config |
|---|---|
| Base | `configs/ablation/ablation_base.json` |
| Base + TEM | `configs/ablation/ablation_base_tem.json` |
| Base + RAPM | `configs/ablation/ablation_base_rapm.json` |
| Base + GIT | `configs/ablation/ablation_base_git.json` |
| Base + TEM + RAPM | `configs/ablation/ablation_base_tem_rapm.json` |
| Base + RAPM + GIT | `configs/ablation/ablation_base_rapm_git.json` |
| Base + TEM + GIT | `configs/ablation/ablation_base_tem_git.json` |
| TERPNet (full) | `configs/terpnet_cod.json` |

`model.use_tem`, `model.use_rapm` and `model.use_git` remove a module rather than shrink it: TEM becomes
an identity, RAPM is skipped (the read-out is the TEM output), and GIT is replaced by a plain
`concat + 3x3` fusion of the same width. Measured parameter counts of the seven variants span
20.67–20.84 M, i.e. within 0.7 % of the full model — the comparison therefore varies the *mechanism*
rather than the capacity, which is the point of the table.

```bash
for c in configs/ablation/ablation_*.json; do
  n=$(basename "$c" .json)
  python tools/train.py --cfg "$c" --seed 0 --out "runs/$n"
  python tools/test.py  --cfg "$c" --ckpt "runs/$n/last.pth" --splits COD10K CAMO NC4K \
      --json-out "runs/$n/test.json"
done
python tools/test.py --cfg configs/terpnet_cod.json --ckpt runs/s0/last.pth \
    --splits COD10K CAMO NC4K --json-out runs/s0/test.json
```

> **Note.** The ablation numbers printed in the paper were produced with the authors' original code, in
> which the removed modules also removed their parameters. The variants above are capacity-matched, so
> their absolute scores will sit a little higher than the corresponding rows of Table 6; the ordering of
> the variants is what the table is meant to establish.

## Figures 4 and 5

Fig. 4 (PR and F-measure curves) is produced by `terpnet.metrics.pr_curve` and
`terpnet.metrics.fmeasure_curve` over the predictions written by `tools/test.py`. Fig. 5 is a
qualitative panel; the predictions are the same files.

## Table B1 — controlled probe of the two operator choices

No benchmark data is read; the task is generated procedurally.

```bash
python tools/synthetic_probe.py --seeds 3 --epochs 10 --n-train 400 --size 96 --device cuda
```

Expected, to within seed noise (mean ± s.d. over three seeds, S_alpha):

| variant | intact | constant P^G | shifted P^G | inverted P^G |
|---|--:|--:|--:|--:|
| full model | 0.768 ± 0.032 | 0.686 ± 0.034 | 0.566 ± 0.029 | 0.202 ± 0.066 |
| multiplicative gate | 0.758 ± 0.040 | 0.640 ± 0.026 | 0.520 ± 0.023 | 0.190 ± 0.053 |
| concatenation instead of interleaved fusion | 0.777 ± 0.037 | 0.648 ± 0.024 | 0.557 ± 0.027 | 0.201 ± 0.041 |

A full run takes about eight minutes on a laptop GPU and writes `synthetic_probe.json` with the
per-seed values.

## Figures 5 and 6 — metric distribution and qualitative panel

```bash
python tools/make_metric_figure.py --out figures/metrics.png          # Fig. 5 (from the tables)
python tools/predict.py --cfg experiments/config_b4.json \
    --ckpt runs/main/last.pth --split COD10K --out runs/main/preds/COD10K
python tools/make_curves_figure.py --run ours=runs/main/preds \
    --gt data/COD/Test --split CAMO COD10K NC4K --out figures/curves.png
python tools/make_qualitative_figure.py --ours runs/main/preds --base runs/base/preds \
    --split COD10K --n 6 --out figures/qualitative.png
```

`make_metric_figure.py` reads the transcribed values of Tables 1--3 and adds no measurement.
`predict.py` dumps per-image probabilities; the two figure scripts then rebuild the panels at
300--600 dpi from those files, so a figure can only display a run whose predictions exist on disk.

## Figure 4 — cost versus accuracy

```bash
python tools/make_efficiency_figure.py --out figures/efficiency.png
```

Uses the published values of Table 5 only; no measurement is made.

## Seeds, variance and significance

```bash
for s in 0 1 2 3 4; do
  python tools/train.py --cfg configs/terpnet_cod.json --seed $s --val-split 0.1 --out runs/s$s
  python tools/test.py  --cfg configs/terpnet_cod.json --ckpt runs/s$s/best.pth \
      --json-out runs/s$s/test.json
done
python tools/multi_seed.py --results runs/s*/test.json
```

The last command prints mean ± s.d. per split and metric, and can be extended to a paired exact
Wilcoxon signed-rank test against another method's per-seed values (`wilcoxon_exact`).
