# Scale-adaptive reverse attention in TERPNet

This optional experiment tests whether the spatial mean of a coarse foreground probability
map can guide fusion. It is one coefficient per image. It cannot distinguish a single
large object from many small objects with the same combined foreground fraction.

## Operator and controls

Resize coarse logits to the texture grid before applying sigmoid. Let R be the
complement of the probability, a = mean(1 − R), and w = a² / (a² + 0.1²).
For each texture group T, mix the two equal-width inputs

- insertion A = [T, R]
- multiplication B = [R T, mean_channels(R T)]

Feed (1 − w) A + w B into the original dense convolution after concatenating groups.
The optimized implementation in [scale.py](../terpnet/scale.py) computes this directly.
No new trainable parameter or second decoder is introduced. The same coefficient drives
three residual stages, with gradients through the probability map and its mean.
Only input imagery is used at inference. At predicted fractions 0.05, 0.10 and 0.20,
the gate receives weights 0.20, 0.50 and 0.80. The crossover is a fixed hypothesis.

| Training arm | RAPM mode | Gate fraction | Auxiliary coarse BCE |
|---|---|---|---|
| adaptive | scale_adaptive | w | 0.5 |
| fixed | scale_fixed | 0.5 | 0.5 |
| insert | insert | 0 | 0.5 |
| multiply | multiply_matched | 1 | 0.5 |

BCE uses area-resampled training masks on the coarse grid. It is off by default
in older configs. A separate fixed-weight intervention replaces w by 0.5 or
1 − w **after** fitting the adaptive head. The two original head baselines use
no auxiliary BCE. Comparing insert with the original full head estimates the
effect of adding coarse supervision. Comparing adaptive with the original head
changes both supervision and routing. In the adaptive graph the inserted channels
are distinct. The single-response folding rule for pure insertion does not apply.

## Fixed-feature experiment

Use a compatible torch/torchvision pair and the [base dependencies](../requirements.txt).
A complete run expects Train/{Imgs,GT} and Test/<split>/{Imgs,GT} with COD10K,
CAMO, NC4K and CHAMELEON. The feature cache is 224 square. See [the base
protocol](../REPRODUCE.md) for preprocessing, architecture, metrics and seed pairing.
Use empty output directories. Checkpoints and datasets are local inputs.

```bash
python -m experiments.cache_features --data data/COD --out runs/scale_cache --extra-tests --device mps
python -m experiments.paired_heads --cache runs/scale_cache --out runs/baselines --arms full rapm_only --device mps
python -m experiments.scale_train --cache runs/scale_cache --runs runs/scale --device mps
python -m experiments.scale_eval --cache runs/scale_cache --runs runs/scale --prior runs/baselines --device mps
python -m experiments.scale_stats --runs runs/scale
python -m tools.plot_scale --runs runs/scale --out runs/plots
```

The optional plotter needs matplotlib. Replace mps consistently with cuda or cpu as appropriate.
An existing base cache can be copied using `--reuse runs/features` on the first command.
The copy checks input hashes and sample order. Reusing the previous pair of baseline
checkpoints requires the same filtered training set, backbone, device and training settings.
If the extra splits introduce any new exclusions, fit the baselines with the new cache.
The extra CHAMELEON split contains 76 images and NC4K contains 4,121.

Seeds 0–7, two epochs, Adam at 0.001, batches of 32, final step only. No test selection.
The primary family is adaptive minus each of the three matched controls for NC4K
S-alpha. Report mean and sample SD of paired differences, unadjusted 95% paired t
intervals and exact two-sided Wilcoxon signed ranks with Holm adjustment across three
contrasts. Other datasets, adaptive E, MAE, area groups and interventions are exploratory.
The evaluation CSV records the implied natural weight for all heads. Only adaptive
uses it directly. `statistics.json` also records per-seed rank correlation and absolute
area error, with image group boundaries at 5% and 20% of the binary evaluation mask.

## Existing external checkpoints

Use a trusted [DGNet checkout](https://github.com/GewelsJI/DGNet/tree/1ecc47a64245c247bc6fa73cb068e606cf0fb420)
with torchvision and timm. Supply DGNet-S.pth and DGNet.pth in lib_pytorch/snapshot.
The adapter drops only the unused classification layer when present. It loads the
remaining tensors strictly and records checkpoint and source hashes.

```bash
python -m experiments.scale_external --dgnet-root /path/to/DGNet --data data/COD \
  --runs runs/scale --out runs/external --device mps
```

These are existing weights with unmatched training histories. They use the same
224-square grid and raw sigmoid scoring here. The original DGNet evaluation uses a
different resize and normalization protocol. Do not compare these scores directly
with published leaderboards.

## Full graph, independent of the frozen-feature study

```bash
python tools/verify_deploy.py --cfg configs/scale/adaptive.json --out equivalence.json
python tools/train.py --cfg configs/scale/adaptive.json --dry --device cpu
python tools/profile.py --cfg configs/scale/adaptive.json --compare configs/scale/fixed.json \
  configs/scale/insert_aux.json configs/scale/gate_aux.json --deploy --size 352 \
  --device mps --iters 40 --rounds 5 --warmup 10 --balanced --seed 0 --json-out runs/timing0.json
```

Repeat timing with seed 1 and a different output file. Five graphs occupy each order
position once per session. Random weights and a resident input isolate the forward
graph. The complexity count covers Conv2d and Linear only. Auxiliary supervision
adds no inference layer. Compact adaptive evaluation prunes unused semantic outputs.

The following separate end-to-end queue plans 32 jobs. The 352-square custom B4
configuration uses 100 epochs and a batch of 36. Check device capacity. It does not
load the frozen diagnostic weights. Pass a compatible initialization explicitly.
Without it, training starts from scratch. All four variants must share the same recipe.

```bash
python experiments/queue.py --list --cfg configs/terpnet_cod.json --only adaptive fixed insert_aux gate_aux
python experiments/queue.py --run --cfg configs/terpnet_cod.json --only adaptive fixed insert_aux gate_aux \
  --device cuda --data data/COD --out runs/scale_full --backbone-weights /path/to/compatible.pth
python -m experiments.scale_end_to_end --root runs/scale_full
```

The full queue evaluates CAMO, COD10K and NC4K. It has a distinct model, training
duration, input resolution and evaluation protocol. Report it separately.

## Post hoc calibration diagnostic

This optional sensitivity experiment follows inspection of the primary results.
Freeze the eight adaptive checkpoints. Fit a nonnegative-slope least-squares line
from coarse foreground mass to annotated area on the same filtered training
images for each fitted head. Save those coefficients **before** loading NC4K.
Clip the corrected fraction to [0, 1]. Replace only the scalar gate, leaving
the reverse map and the trained convolutions unchanged. The intervention is
evaluated on NC4K only. The per-image CSV keeps the original proxy and
natural (uncorrected) gate for alignment. The recorded coefficients reconstruct
the corrected gate. This is in-sample calibration, with no independent validation
split. It is exploratory and does not modify the primary tests.

```bash
python -m experiments.scale_calibration --cache runs/scale_cache --runs runs/scale \
  --out runs/calibration --device mps
```
