# Reproducible comparisons

Run commands from the project root. Archive the Git commit and the installed package versions
with each run. Keep caches, prediction maps and checkpoints outside version control.
Direct training, the frozen probe and timing are different experiments.

## 1. Paired head diagnostic

This experiment uses real images and labels. It does not reproduce an end-to-end training run.
The feature extractor is a frozen torchvision EfficientNet-B4 with ImageNet-1K V1 weights.
The weights download on first use. Install a compatible torchvision build alongside torch.
The split layout for this diagnostic is `Train/{Imgs,GT}`, `Test/COD10K/{Imgs,GT}` and
`Test/CAMO/{Imgs,GT}`. Set the root path accordingly.

```bash
python -m pip install torchvision
python -m experiments.cache_features --data data/COD --device mps --out runs/features
python -m experiments.paired_heads --cache runs/features --out runs/paired --device mps
python -m experiments.paired_stats --runs runs/paired
python -m experiments.area_diagnostic --cache runs/features --runs runs/paired
python -m experiments.stress_heads --cache runs/features --runs runs/paired --device mps
python -m experiments.stress_heads --cache runs/features --runs runs/paired --device mps --summarize
```

- The cache validates 4,040 training, 2,026 COD10K test and 250 CAMO test pairs. Exact
  file hashes identify train/test repeats and repeated training images. The model stays in eval
  mode throughout caching. Excluded features are filtered out before any fitting. Inspect
  `manifest.json` and `protocol.json` for the exclusion list, dataset digests and versions.
  This check does not detect re-encodings or similar scenes.
- RGB images are resized to 224 × 224 with bilinear interpolation and ImageNet normalization.
  Binary masks are resized by nearest neighbor. Cache layers 2, 3, 5 and 7 of the torchvision
  features, pooling layer 2 by a factor of two. Cached tensors are FP16, training is FP32.
- Project the four inputs to 16, 32, 48 and 64 channels. Train only the adapters, texture and
  semantic heads, RAPM and applicable fusion modules. Use two epochs, Adam at 0.001,
  batch 32 including the last partial batch, no augmentation or test selection, 56 × 56 training
  masks and the segmentation loss plus a unit-weight Sobel term. Evaluate the final state
  with raw sigmoid probabilities at 224 × 224. No per-image contrast stretching or TTA.
- Seeds 0–7 are paired by initialization of shared tensors and minibatch order.
  Each arm has weights, per-image CSV files and a metrics JSON. Reruns skip completed arms
  under an identical protocol. Use a new output folder after a code change.
- `by_seed.csv` reports every seed. `statistics.json` includes paired differences,
  sample SD, and unadjusted two-sided 95% Student t intervals for the mean paired difference.
  These intervals assume approximately normal differences. Independent training seeds are
  the units, conditional on the same images and feature extractor. For COD10K S-alpha only,
  compare full minus RAPM-only, matched gate and contiguous GIT. Use two-sided exact signed
  ranks under sign symmetry, excluding zeros, averaging tied ranks, with Holm adjustment over
  those three comparisons. Other metrics and the TEM-by-GIT interaction are exploratory.
  Missing seeds and image mismatches stop aggregation.
- The post hoc area diagnostic records foreground fractions in `fractions.csv` on the 224 × 224
  binary evaluation grid. `area.json` groups images below 5%, from 5% to below 20% and
  at least 20% by total annotated area. It includes each seed's full-minus-control differences
  and the large-minus-small contrast with descriptive, unadjusted intervals. Interpret these
  results as exploratory. The same seeds and encoder are used on both test sets.
- `stress.json` compares post-training interventions on the same images. Flat sets coarse
  logits to zero. Shift uses circular displacement of one cell in **each** spatial direction,
  corresponding to eight input pixels along each axis. Invert negates logits. The contrast
  is (perturbed − clean) for the full head minus the same change in a control.
  A positive S-alpha contrast indicates less degradation for the full head.
  The script also compares original and folded logits on the first test batch of each full head.

## 2. End-to-end training and evaluation

The full network uses a separate trainable texture encoder and custom semantic backbone.
The queue supports the layouts in the README. By default it uses the local 60-epoch,
batch-8 configuration. To select the larger schedule explicitly use

```bash
python experiments/queue.py --list --cfg configs/terpnet_cod.json
python experiments/queue.py --run --cfg configs/terpnet_cod.json --data data/COD \
    --device cuda --out runs/full100 --only main rapm gate order tem_rapm rapm_git --seeds 0 1 2 3 4 5 6 7
python experiments/aggregate.py --results runs/full100/results
```

These are 48 full jobs. Check memory for the 36-image batch before running the larger schedule.
The custom encoder accepts a matching state dictionary via `--backbone-weights`.
Stock torchvision B4 weights have different shapes. Loading is strict. Without compatible
weights, results describe a new random-initialization experiment. The queue never imports
weights from the head-only diagnostic. It filters training duplicates against all three test
sets. Shared tensors are initialized from the full model for every arm of a seed.
Inspect each saved config and `split.json`. Earlier versions of the queue discarded overrides.
Use a fresh directory for new runs and audit any old result against its actual checkpoint.

For direct training, configure data paths in the JSON. Include
`"exclude_duplicates": ["CAMO","COD10K","NC4K"]` inside `data` for the same split audit.
The training CLI can optionally hold out a validation fraction. This uses a separate,
unaugmented dataset. The default selects the final epoch.

```bash
python tools/train.py --cfg configs/terpnet_cod.json --device cuda --seed 0 --out runs/example
python tools/test.py --cfg configs/terpnet_cod.json --device cuda --ckpt runs/example/last.pth \
    --splits COD10K CAMO NC4K --json-out runs/example/test.json
python tools/predict.py --cfg configs/terpnet_cod.json --device cuda --ckpt runs/example/last.pth \
    --split COD10K --out runs/example/predictions/COD10K
```

The evaluation loader resizes masks to the configured square grid. MAE and S-alpha use
continuous probabilities. E-phi uses an adaptive threshold. The historical weighted-F
accumulator uses beta 0.3. The standalone function defaults to 1.0. Match preprocessing,
resolution, normalization and metric settings before using numbers from another pipeline.

## 3. Latency and graph verification

```bash
python tools/verify_deploy.py --out equivalence.json
python tools/profile.py --cfg configs/terpnet_cod.json --size 352 --breakdown
python tools/profile.py --cfg configs/terpnet_cod.json --device mps --deploy \
    --compare configs/ablation/ablation_base_rapm.json \
    configs/ablation/rapm_multiply_matched.json configs/ablation/git_contiguous.json \
    --size 352 --warmup 10 --iters 50 --rounds 5 --balanced --json-out runs/latency.json
```

To time the two EfficientNet variants in [DGNet](https://github.com/GewelsJI/DGNet/tree/1ecc47a64245c247bc6fa73cb068e606cf0fb420)
install torchvision and timm, add `--dgnet-root /path/to/DGNet`, and change `--rounds` to 7.
Only use trusted local code. A compatibility alias supplies the old torchvision utility.
The external backbone is constructed without downloading classification weights.
All models use random weights and the same resident random FP32 input. Timing covers each
batch-one forward with device synchronization, excluding file I/O, transfers, preprocessing
and postprocessing. Aggregate raw times over rounds. FPS equals 1,000 divided by mean
latency in milliseconds. Balanced order rotates through each position once per block.
MACs × 2 counts Conv2d and Linear only. Neither a latency nor a deployment metric can be
derived from that count alone. Verify output agreement separately with trained weights.

## 4. Synthetic control

```bash
mkdir -p runs
python tools/synthetic_probe.py --device mps --seeds 3 --epochs 10 --n-train 400 \
    --size 96 --variants insert,multiply_matched,contiguous --out runs/synthetic.json
```

The prior script rolled a singleton channel axis and the height axis by eight coarse cells.
The new spatial shift and matched controls change the experiment. Earlier synthetic tables
should remain labeled historical. No real benchmark image is used by this command.
