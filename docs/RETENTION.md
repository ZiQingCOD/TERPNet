# Learning texture recovery independently of spatial redistribution

This is a new 224 × 224 full-network protocol. The earlier [spatial study](SPATIAL.md)
uses different training settings. Use revision af265252e8 for an exact source-hash
audit of the earlier study.

## What the model controls

Let P denote the coarse foreground probability, R = 1 − P and X the incoming
texture of one refinement stage. Under the earlier interpolation, the multiplier
on X is g = R + AP. Even a circular shift of A can change average g. Moreover,
constant mean g need not preserve the sum of absolute gated feature values.

The new rule learns a per-image scalar s from the mean probability, mean
4P(1−P) and mean local score via a sigmoid with an intercept. Its four parameters
start at (logit(0.2), 0, 0, 0). A shared image-level scalar is used in three
stages. The local score is the previous insertion map computed from the initial
enhanced texture, uncertainty, local probability range and texture contrast.

At each stage set H = mean over channels of |X|. Center the score and remove its
projection on centered P and the orthogonalized centered PH. Let z denote the
recentered residual. Each image and stage uses

    A = s + s(1−s) z / max(max |z|, 0.05)
    g = R + AP
    group input = [g X_j, R (s + (1−s) mean_channels(X_j))]

Because the normalized residual lies in [−1,1], A lies in [s², 2s−s²].
The extra channel depends on s alone for a given X and R. In exact arithmetic
with nondegenerate bases, the residual has zero mean and zero inner product
with P and PH. Therefore three spatial means agree with those of the uniform
s rule on the **same stage input**.

* Mean A equals s.
* Mean g equals mean(R + sP).
* Mean Hg equals mean H(R + sP). Since g is nonnegative, this controls the
  mean absolute texture entering the main channels of the fusion convolution.

A variance floor of 1e-12 prevents division by zero. The evaluation measures
all three errors per image per stage, including degenerate cases. Different
networks and earlier interventions can produce different X and P. The
constraints do not equate downstream feature energy, distributions or masks.

## Predeclared design

| Arm | Input rule | Purpose |
|---|---|---|
| local | Learned s with spatial projection | Proposed operator |
| uniform | Learned s, A = s | Same parameter count and matched initialization |
| matched | [RX_j, mean(RX_j)] | Width-matched multiplication, no controller |
| multiply | RX_j only | Bare multiplication with a narrower convolution |
| fixed | Projected map with s = 0.20 | Separately trained strength ablation |

The primary endpoint is the paired local minus uniform difference in final
NC4K Sα over seeds 20 through 25. Compute image means within seed, a two-sided
exact Wilcoxon signed-rank test and an unadjusted paired 95% t interval.
All other analyses are descriptive. The benchmarks were used previously.
There is no claim of preregistration or blind external validation.

Pretrained ResNet-18 and all other parts are unfrozen. Training, development
and testing use 224 pixels. Of the 4,031 training pairs left after exact file
deduplication, 383 are reserved by a deterministic hash for development MAE.
The remaining 3,648 pairs give 114 batches of 32 per epoch. Use identical
sample permutations and horizontal flips across the five fitted arms.
Train 30 epochs with AdamW and cosine decay to 1% of each initial rate.
The encoder, head and controller start at 0.0001, 0.001 and 0.005 respectively.
Weight decay is 0.0001 except for the unpenalized controller. The shared loss
uses 1 + 5 |avg31(Y) − Y| for normalized boundary-weighted BCE and soft IoU,
gradient MSE and half-weight coarse BCE. Epochs 3 and 15 serve as diagnostics.
Only epoch 30 is the final endpoint. No selection uses development or test scores.

## Reproduction

Use the data layout in [SPATIAL.md](SPATIAL.md). Run from the repository root.
Use a new directory for each changed configuration. Training saves a resumable
model plus optimizer every three epochs. A completed run retains its three
milestone weights, epoch histories, gradient checks and parameter changes.
Reissuing the commands validates existing files before skipping completed work.

```bash
python -m pip install -r requirements-spatial.txt
python -m unittest discover -s tests -v
DATA=/path/to/COD
RUN=runs/retention
DEVICE=mps
python -m experiments.spatial_data --data "$DATA" --cache "$RUN/cache" --train-size 224 --test-size 224
python -m experiments.retention_train --cache "$RUN/cache" --runs "$RUN/runs" --device "$DEVICE"
python -m experiments.retention_eval --cache "$RUN/cache" --runs "$RUN/runs" --out "$RUN/eval" --device "$DEVICE"
```

The evaluation script can also follow a running trainer using --wait 14400
after protocol.json exists. The limit applies per model. Each primary path is
checked against the ordinary model forward. It scores NC4K at all milestones
and COD10K, CAMO and CHAMELEON at the final milestone. Scoring uses raw sigmoid
outputs and the same metric definitions as SPATIAL.md. The local NC4K pass
also applies five fixed-weight interventions. Uniform, half-grid shift **before
reprojection**, no projection beyond centering, fixed s and the matched
multiplication endpoint are separate from independent training. The
unprojected control is expected to lose the gain and absolute mass constraints.
The per-image NPZ files contain names, columns and arrays of shape N × 3 × K.

After training and evaluation, verify and aggregate all files. Time the trained
networks when no other model job is running on the accelerator.

```bash
python -m experiments.retention_stats --runs "$RUN/runs" --eval "$RUN/eval" --manifest "$RUN/cache/manifest.json" --out "$RUN/summary"
python -m experiments.retention_latency --runs "$RUN/runs" --out "$RUN/latency.json" --device "$DEVICE"
python -m experiments.retention_calibrate --runs "$RUN/runs" --eval "$RUN/eval" --cache "$RUN/cache" --out "$RUN/calibration" --device "$DEVICE"
```

The statistics command checks the source hashes, checkpoint identities, split,
paired input order, first gradients, final parameter changes, file digests,
image order and reported means. Inspect `audit.failed_tables` and `audit.maxima`
in statistics.json before interpreting the constraints. A zero failure count
concerns the projected and constant rules only. The unprojected stress test is
reported separately. Latency includes synchronization on every forward, two
independent schedules and 400 timed calls per arm per schedule. The reported
operation count covers convolutions and linear layers only.

A supplementary, exploratory intervention holds s at the model's mean predicted
value over the 383 development images. It replaces only the four controller
parameters in memory. NC4K masks never set this constant. The paired change
is intervention minus intact, for local and uniform separately. This tests
sensitivity to image conditioning without the potentially large average
strength change caused by forcing 0.20. It is not a refit of a learned intercept.

### Additional context and figures

The [ESCNet project](https://github.com/suy9/ESCNet/tree/b80bb3004a2ea45dcaf7314445cfbf57cf827fe4)
provides archived 8-bit predictions for CAMO, COD10K and NC4K. Use the linked
ESCNet_Preds.zip as supplied. The separate map-only comparison uses exact
filename stems, division by 255 and bilinear resizing to the evaluation grid.
Neither the original inference size nor the normalization history is controlled.
No ESCNet code, weights, images or maps are redistributed here.

```bash
python -m experiments.retention_maps --cache "$RUN/cache" --archive /path/to/ESCNet_Preds.zip --out "$RUN/ESCNet"
python -m pip install matplotlib
python -m tools.plot_retention --summary "$RUN/summary" --pilot docs/retention/pilot.csv --examples "$RUN/eval/seed_20/local/epoch_30/examples.npz" --out "$RUN/figures"
```

The pilot table summarizes the earlier spatial fits at af265252e8. Its A
and g columns refer to the original map, with corresponding shifted variants.
These observations motivated the projection. The pilot uses a different
resolution and loss and is excluded from the new paired analysis.

### Monitoring and recovery

```bash
python -m experiments.retention_progress --runs "$RUN/runs" --eval "$RUN/eval"
```

This reads the existing records without loading the models. File counts indicate
progress only. Run the statistics command for validation. If a training process
has stopped, run the same training and evaluation commands with the same
environment, data and output paths. Never run two trainers in one run directory.
The trainer resumes the optimizer from the most recent three-epoch snapshot.
One or two logged epochs after that snapshot may be replayed. Epoch-seeded
permutations and flips are regenerated. GPU execution is not guaranteed to
be identical on every backend.

## Completed paired study

All 30 full-network fits finished 30 epochs each (102,600 optimizer updates).
The NC4K Sα means at epoch 30 were 0.766668 for Local, 0.766675 for
Uniform, 0.766922 for width-matched multiplication, 0.767138 for
bare multiplication and 0.766143 for fixed strength. The planned Local
minus Uniform contrast was -0.000006, with paired 95% t interval
[-0.001371, 0.001358] and exact two-sided signed-rank
p = 0.84375. Three of six pairs favored each arm. This provides
no evidence of a consistent spatial advantage. It does not establish equivalence.

The largest absolute same-input residuals were 1.19e-07
for mean A, 1.33e-07 for mean gain and
2.5e-07 for mean retained magnitude. These checks
cover all constrained records and exclude the center-only stress test.
The independent development-mean intervention is exploratory.

* [Final scores by metric and seed](retention/final.csv) and [all checkpoints and interventions](retention/scores.csv)
* [Contrasts and integrity audit](retention/statistics.json), [stage diagnostics](retention/moments.csv) and [controller calibration](retention/calibration.csv)
* [Synchronized timing](retention/timing.csv) on Apple M1 Pro, mps, FP32, batch one,
  PyTorch 2.15.0, 224 × 224. Two balanced schedules, 400 timed calls per arm per session.
* [External context](retention/external.csv). The three DGNet checkpoints used
  the same test arrays as the earlier spatial study. We rechecked all split
  digests and scores. ESCNet values use released image maps with uncontrolled
  upstream preprocessing. External models were not trained under this schedule.
