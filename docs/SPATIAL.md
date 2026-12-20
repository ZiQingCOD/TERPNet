# Local spatial reverse attention in TERPNet

This is an independent end-to-end reconstruction with an ImageNet-initialized ResNet-18. Its input sizes, backbone and short schedule differ from the historical widened B4 experiment. The earlier paper checkpoints are unavailable. The original model defaults remain unchanged.

## Reading the evidence

The sole planned primary comparison is **local versus retrained spatial mean on NC4K structure measure**. The mean over six paired differences was +0.001770 (sample SD 0.002033, unadjusted paired 95% t interval −0.000364 to +0.003903, exact two-sided signed-rank p = 0.09375). Five of six differences were positive. This result leaves the benefit of spatial variation unresolved. The same benchmarks had been used in earlier experiments.

| NC4K model | Sα | MAE ↓ | Adaptive E | Weighted F | Boundary F |
|---|---:|---:|---:|---:|---:|
| Local | 0.70553 | 0.13907 | 0.77525 | 0.40371 | 0.32819 |
| Mean | 0.70376 | 0.13939 | 0.77663 | 0.40088 | 0.32132 |
| Insertion | 0.70329 | 0.13868 | 0.77738 | 0.40025 | 0.32090 |

Averaging or shifting the map at inference improved Sα in all six local fits. In an additional analysis, removing texture modulation lowered Sα by 0.004665. Matching the mean insertion coefficient per image left a difference of +0.000032. Spatial location and strength therefore need separate controls. The best observed inference intervention is exploratory and was not used to replace the primary model.

Six additional RAPM-only fits scored 0.63635 mean Sα on COD10K. Full insertion scored
0.64745 and local routing scored 0.64836. Full insertion exceeded the RAPM-only
reference in five of six pairs (mean difference +0.01110, unadjusted interval
+0.00054 to +0.02167). This exploratory comparison changes both TEM and the fusion
module, as well as the parameter count. It cannot verify the historical ablation.

The [per-seed results](spatial/scores.csv), [fixed-weight controls](spatial/interventions.csv) and [timing results](spatial/latency.csv) contain no image files or checkpoints. DGNet evaluations use independently trained weights. All secondary comparisons are descriptive. Only the three main arms share the same initial parameter digest.

## Operator

At stride four, let T be the enhanced texture, P the sigmoid of the upsampled coarse logit, R = 1 − P and M the valid 3 × 3 average of T. D is the local 3 × 3 range of P and U = 4P(1 − P). The function mean_c averages over channels.

    C = mean_c(abs(T-M)) / (mean_c(abs(T) + abs(M)) + 1e-6)
    A = (U + (1-U)*D) * (1+C)/2
    Z_j = A [X_j, R] + (1-A) [R X_j, mean_c(R X_j)]

A is insertion strength. The Python function local_gate returns **1 − A**, the multiplication weight. The same field is used in four groups and three residual stages. Each stage uses its own dense fusion convolution. All three main models have 11,415,951 parameters. The mean model broadcasts the spatial mean of the coefficient within each image and still uses spatial R. The retrained arms can learn different P. Only replacing the coefficient in the same network holds the input representation fixed.

## Reproduction

Run from the repository root using a compatible PyTorch and torchvision pair. The recorded environment used Python 3.12.14, torch 2.15.0, torchvision 0.29.2, NumPy 2.2.6, SciPy 1.15.3, Pillow 11.3.0, OpenCV headless 4.14.0.94 and timm 1.0.32. CPU and CUDA are alternative devices. Numerical identity across backends is not assumed.

Place legally obtained files under Train/{Imgs,GT} and Test/{NC4K,COD10K,CAMO,CHAMELEON}/{Imgs,GT}. The input pool contains 4,040 train pairs and 4,121 / 2,026 / 250 / 76 test pairs. The recorded run excluded seven training files with identical test bytes and two repeated training files, leaving 4,031. Re-encoded duplicates can evade this audit. Use fresh output folders for any changed settings.

```bash
python -m pip install -r requirements-spatial.txt
python -m unittest discover -s tests -v
DATA=/path/to/COD
R=runs/spatial
CACHE=$R/cache
DEVICE=mps
python -m experiments.spatial_data --data "$DATA" --cache "$CACHE"
cp "$CACHE/manifest.json" "$R/manifest.json"
python -m experiments.spatial_train --cache "$CACHE" --runs "$R/full" --device "$DEVICE"
python -m experiments.spatial_eval --cache "$CACHE" --runs "$R/full" --device "$DEVICE"
python -m experiments.spatial_stats --runs "$R/full" --manifest "$R/manifest.json" --out "$R/full"
python -m experiments.spatial_examples --cache "$CACHE" --runs "$R/full" --out "$R/examples.npz" --device "$DEVICE"
python -m tools.plot_spatial --runs "$R/full" --examples "$R/examples.npz" --out "$R/figures"
```

Only RGB and binary masks are cached. The runner loads torchvision ResNet18_Weights.IMAGENET1K_V1, discards its classifier and optimizes the full segmentation model from pixels. Seeds 10–15 each use three epochs at 160 pixels, batches of 32 including the final short batch, horizontal flips, AdamW and final checkpoints. Each checkpoint has a matching train.json, block gradient norms, weight changes and epoch history. Reissuing the training command skips completed runs after identity checks. An interrupted individual fit restarts from its seed. Use the matching model metadata in each last.pth via experiments.spatial_eval.get_model. A custom run with different seeds must pass the same seed list to the statistics program. The published figure and report scripts require the full six-seed design.

Evaluation uses a 224 grid, raw sigmoid outputs and no test augmentation. Sα uses α = 0.5, adaptive E uses min(2 × mean probability, 1), and weighted F uses β = 1. Boundary F thresholds at 0.5 and uses foreground minus a replicated-border 3 × 3 erosion. Chebyshev tolerance is two pixels. Two empty contours score one, one empty contour scores zero. Boundary insertion means use a dilated true contour and its complement. Ground truth is only used for supervision and measurement.

The local NC4K pass also tests mean, half-grid roll, texture factor fixed at one, U = 0 and D = 0 in the same checkpoints. These interventions report all metrics except weighted F. Full model scoring uses separate ordinary forwards or a checked equivalent inference path.

## Additional diagnostics after the primary analysis

```bash
python -m experiments.spatial_strength --cache "$CACHE" --runs "$R/full" --out "$R/strength" --device "$DEVICE"
python -m experiments.spatial_train --cfg configs/spatial/rapm_only.json --arms insert --cache "$CACHE" --runs "$R/component" --device "$DEVICE"
python -m experiments.spatial_eval --arms insert --cache "$CACHE" --runs "$R/component" --device "$DEVICE"
python -m experiments.spatial_component --runs "$R/full" --component "$R/component" --manifest "$R/manifest.json"
```

The strength analysis rescales the original A to the mean produced by dropping U, and rescales the texture-free A to the original mean. Both operations only decrease strength. It checks the three common inference paths against the earlier per-image records. The two pure endpoints here are applied to learned local weights. The separately trained component reference keeps insertion, disables TEM and substitutes plain convolutional fusion for GIT. It shares data and the training schedule with full insertion. Its parameter allocation differs. The component comparison cannot separate the two architectural changes.

## External checkpoints and timing

Use a trusted [DGNet checkout](https://github.com/GewelsJI/DGNet/tree/1ecc47a64245c247bc6fa73cb068e606cf0fb420) with DGNet-S.pth, DGNet.pth and DGNet-PVTv2-B3.pth under lib_pytorch/snapshot. The runners load these models locally, skipping only unused ImageNet classifier keys. Use the same device and stop competing GPU jobs before timing.

```bash
DG=/path/to/DGNet
python -m experiments.spatial_external --dgnet-root "$DG" --pvt --cache "$CACHE" --runs "$R/full" --device "$DEVICE" --out "$R/external"
for ORDER in 124 125; do
  python -m experiments.spatial_latency --runs "$R/full" --device "$DEVICE" --dgnet-root "$DG" --pvt --order-seed "$ORDER" --out "$R/latency_$ORDER.json"
done
python -m experiments.spatial_report --root "$R" --out "$R/summary"
```

Timing also works without the two external model flags. The final combined report expects all three external networks. Each session uses six position-balanced rounds per size, ten warm-ups per block and 40 synchronized batch-one FP32 forwards. At 224 pixels the local fit measured 11.34 ms median in both Apple M1 Pro sessions. Disk I/O, preprocessing and host transfer are excluded. Convolution and linear FLOPs omit elementwise routing, attention matrix products, pooling and memory traffic. The two order seeds are repeat measurements on the same hardware.
