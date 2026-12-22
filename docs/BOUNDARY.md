# Boundary-conditioned texture recovery

This experiment uses the projected retention backbone. A new output correction
is evaluated with freshly trained controls. The earlier COD10K boundary result
was exploratory. All four benchmarks have been used in development.

## Mechanism

The model accepts only normalized RGB. At stride four the new head concatenates
the 16-channel fused texture input, its 3 × 3 local high-pass residual, all 16
subpixels of the high-pass residual of the channel-averaged normalized input
and the local 4 × 4 average of the decoder probability. Pooling for the two
high-pass filters excludes padding. Two 24-channel convolutions with batch
normalization and ReLU feed separate pixel-shuffle readouts. One estimates
a band probability B by sigmoid. The other estimates a signed texture correction
D by tanh. The strength is 4 times a sigmoid of a learned linear function
of 1, mean B, mean 4P(1−P) on the pooled grid and mean |D|. It starts at 2.

Boundary adds s B D to the original decoder logits. Uniform replaces B by
mean(B |D|) / max(mean |D|, 1e−8). This removes spatial variation from the
gate while retaining the signed texture field. For a given input with active
denominator the absolute logit change has exactly the same spatial mean.
The independently fitted networks may produce different signed fields and
strengths. The uniform control does not fix the spatial distribution of D.

## Planned training and analysis

The local plan was saved before training (SHA-256
f462c73f9adb72e41765534cdad07de5ae108d725c7f91303c5c45103965f8a4).
No external preregistration or blind validation is claimed.

| Key | Fit |
|---|---|
| boundary | Spatial correction with explicit band loss |
| uniform | Same weights at initialization and same loss, scalar gate |
| prior | Previous projected retention architecture, trained afresh |
| auxiliary | Band loss without a decoder correction |
| unsupervised | Spatial correction without the extra band loss. The other supervised losses remain active |

Every fit trains all parameters for 30 epochs from fresh paired starts
(seeds 30–35). Use the same 224-pixel data, exclusion list, 3,648 training
images, 383 monitoring images, optimizer and shared losses as in
[the earlier study](RETENTION.md). The new amplitude uses the same learning
rate as the previous controller. The auxiliary term is 0.30 times the sum
of normalized fivefold positive-weight BCE and soft Dice loss. Targets
are 5 × 5 local maxima minus local minima of the mask. Only the loss sees the
target during fitting. The validation set does not select checkpoints.

The primary comparison is Boundary minus Uniform at epoch 30, macro-averaging
boundary F with a two-pixel Chebyshev tolerance over NC4K, COD10K, CAMO and
CHAMELEON. Each image contributes equally within each dataset and each dataset
receives one quarter of the weight. The independent units are the six paired
training seeds. Report an unadjusted paired 95% t interval and two-sided
exact Wilcoxon signed-rank p. All other contrasts are descriptive, including
one- and three-pixel tolerances and structure measure. Earlier NC4K checks
at epochs 3 and 15 do not change the endpoint. The five inference interventions
turn correction off, impose equal-magnitude uniform or shifted gates, hold
s at 2, or zero both explicit high-pass inputs. The shift is circular by
half a grid along both axes and rescales the gate to preserve mean absolute
correction. The peak can change. Audit both matching errors against 1e−5.

## Training

Use the data layout in [SPATIAL.md](SPATIAL.md). Reuse the exact earlier
224-pixel cache or create a new one. Use fresh output directories.

```bash
python -m pip install -r requirements-spatial.txt
python -m unittest discover -s tests -v
RUN=runs/boundary
DEVICE=mps
python -m experiments.spatial_data --data /path/to/COD --cache "$RUN/cache" --train-size 224 --test-size 224
python -m experiments.boundary_train --cache "$RUN/cache" --runs "$RUN/runs" --device "$DEVICE"
```

Repeat the training command after an interruption. The last three-epoch
snapshot restores optimizer and model states. Completed fits and their
checkpoint digests are verified before skipping them. To inspect the
training record without loading the model use experiments.retention_progress
with --runs and --eval set to the new directories.

## Evaluation

```bash
python -m experiments.boundary_eval --cache "$RUN/cache" --runs "$RUN/runs" --out "$RUN/eval" --device "$DEVICE"
python -m experiments.boundary_stats --runs "$RUN/runs" --eval "$RUN/eval" --manifest "$RUN/cache/manifest.json" --out "$RUN/summary"
python -m experiments.boundary_latency --runs "$RUN/runs" --out "$RUN/latency.json" --device "$DEVICE"
```

Evaluation can run alongside training after protocol.json exists by adding
--wait 86400 to the first command. Run timing after both jobs finish. The first
seed is benchmarked in two independently ordered sessions with ten balanced
rounds, 10 warm-ups and 40 synchronized single-image passes per round.

The statistics command verifies checkpoint hashes, common initial parameters,
epoch order, gradients, weight changes, metric tables, source revisions and
diagnostic identities before writing statistics.json. The five arm keys map
to the protocol above. For trained models the sign is Boundary minus control.
Interventions use changed minus intact. Each final benchmark has BF1, boundary_F
(BF2), BF3, S_alpha, MAE, E_adaptive and weighted_F. Interventions omit weighted_F.
Diagnostic tables include the correction magnitude within the true two-sided
band and outside it. An empty region is assigned zero for these two diagnostics.
The target masks are used only after forward inference to measure localization.

To regenerate the vector and raster figures with Matplotlib:

```bash
python -m tools.plot_boundary --summary "$RUN/summary" --examples "$RUN/eval/seed_30/boundary/epoch_30/examples.npz" --out "$RUN/figures"
```

The cases are the first three NC4K names in the manifest. They show predictions
with and without correction from the same checkpoint. The signed scale is fixed
at −4 to +4 across images.

## Exploratory polarity analysis

After inspecting the first seed's first three maps we added a sensitivity
analysis for direction. The main endpoint is unchanged. On every final
Boundary model, leave only the positive or only the negative changes and count
threshold crossings against the mask. The sign filters change total magnitude.
The script rechecks each intact and disabled BF2 against the saved evaluation.

```bash
python -m experiments.boundary_direction --cache "$RUN/cache" --runs "$RUN/runs" --eval "$RUN/eval" --out "$RUN/direction" --device "$DEVICE"
```
