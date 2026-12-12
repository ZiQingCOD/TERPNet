# Switchable comparisons

The paper states three things it does **not** establish: that insertion beats multiplication at
matched cost, that the gradient label is insensitive to its construction, and that the reported
margins survive seed variation. Each is a single flag away in this repository. This file lists them so
that the comparison can be run rather than assumed.

All runs use `configs/terpnet_cod.json` as the parent; only the listed key changes.

---

## 1. Insertion vs. multiplication (the operator of Section 3.4)

| Variant | Key | Config | Params |
|---|---|---|---|
| Insertion (paper) | `model.rapm_mode: "insert"` | `configs/terpnet_cod.json` | 20.81 M |
| Multiplication (PraNet-style gate) | `model.rapm_mode: "multiply"` | `configs/ablation/rapm_multiply.json` | 20.78 M |
| Single append after all groups | `model.rapm_mode: "concat_tail"` | `configs/ablation/rapm_concat_tail.json` | 20.78 M |

```bash
for v in rapm_multiply rapm_concat_tail; do
  python tools/train.py --cfg "configs/ablation/$v.json" --seed 0 --out "runs/$v"
  python tools/test.py  --cfg "configs/ablation/$v.json" --ckpt "runs/$v/last.pth" --splits COD10K
done
```

Parameters agree to within 0.15 %. The paper's hypothesis makes two predictions, both measurable on
the resulting predictions:

1. **Recall inside mislocalized regions.** Take the set of pixels where the coarse head *P*<sup>G</sup>
   is confidently wrong (`|σ(P^G) − Z^C| > 0.5`) and compare recall there between `insert` and
   `multiply`. A multiplicative gate should suppress the true object in those regions; an additive
   channel should not.
2. **Stage-to-stage variance.** Record `‖R_{i+1} − R_i‖ / ‖R_i‖` for *i* = 1,2. Reusing a single
   *R*<sub>1</sub> and reading out additively should give a lower relative change at equal depth.

Both are per-image statistics and need no new training runs beyond the two configs above.

A cheaper first check is the synthetic probe shipped with the repository. It trains both operators on a
procedurally generated camouflage task and evaluates them under corrupted coarse predictions:

```bash
python tools/synthetic_probe.py --seeds 3 --epochs 10 --n-train 400 --size 96 --device cuda
```

The result reported in Appendix B of the paper is directional rather than conclusive: with three seeds,
insertion leads by about 0.05 S_alpha under a constant or shifted coarse prediction with a consistent
sign, but the spread is of the same order and an exact signed-rank test on three seeds cannot go below
p = 0.25. The benchmark-scale comparison remains open.

## 2. Gradient-label construction (Section 3.7)

| Variant | Key | Config |
|---|---|---|
| Sobel, threshold 0.5 (paper) | — | `configs/terpnet_cod.json` |
| Sobel, threshold 0.3 | `model.grad_thr: 0.3` | `configs/ablation/gradient_thr_03.json` |
| Sobel, threshold 0.7 | `model.grad_thr: 0.7` | `configs/ablation/gradient_thr_07.json` |
| Prewitt operator | `model.grad_kernel: "prewitt"` | `configs/ablation/gradient_prewitt.json` |
| No gradient supervision | `train.grad_weight: 0.0` | `configs/ablation/no_gradient_supervision.json` |

The last row is the informative one: it isolates the object-level gradient objective from the presence
of the second stream. `model.grad_label(mask)` exposes the label itself, so the four label variants can
also be inspected without training.

## 3. Seeds, variance and a paired test

```bash
for s in 0 1 2 3 4; do
  python tools/train.py --cfg configs/terpnet_cod.json --seed $s --val-split 0.1 --out runs/s$s
  python tools/test.py  --cfg configs/terpnet_cod.json --ckpt runs/s$s/best.pth \
      --json-out runs/s$s/test.json
done
python tools/multi_seed.py --results runs/s*/test.json
```

`tools/multi_seed.py` reports mean ± s.d. per metric. `wilcoxon_exact(a, b)` in the same module gives
a two-sided exact signed-rank p-value for n ≤ 20 without SciPy, for a paired comparison against any
per-seed baseline values.

## 4. Optional extensions

`configs/terpnet_cod_extended.json` enables four changes that are off in the paper's configuration:
deep supervision at two decoder scales, a parameter-free Haar high-pass input channel, two refinement
passes of RAPM + GIT with an updated coarse map, and dropout on the fused features. The parameter count
is unchanged. These are engineering options, not claims of the paper.

## 5. Cost

```bash
python tools/profile.py --cfg configs/terpnet_cod.json --size 352          # Params, GFLOPs
python tools/profile.py --cfg configs/terpnet_cod.json --device cuda --iters 100   # FPS
```
