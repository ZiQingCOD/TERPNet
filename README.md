# TERPNet for camouflaged object detection

This PyTorch reference implementation combines a texture encoder, texture enhancement (TEM),
reverse-attention positioning (RAPM), grouped texture–semantic fusion (GIT) and a neighbor-connection decoder.
It adapts grouped reverse guidance from [SINet-V2](https://github.com/GewelsJI/SINet-V2/blob/main/lib/Network_Res2Net_GRA_NCD.py#L92-L119)
and grouped cross-stream fusion from [DGNet](https://github.com/GewelsJI/DGNet/blob/main/lib_pytorch/lib/DGNet.py#L55-L93).
The RAPM stages reuse one reverse response in the texture path. GIT applies three different
spatial kernels to mixed groups of features.

This release is a reconstruction. It does not include the original benchmark checkpoints,
their predictions or training logs. No historical accuracy number is an expected output of a command.
The custom B4-scale encoder has an additional width multiplier. Training starts from random
initialization unless a compatible state dictionary is provided.

## Boundary-conditioned texture recovery

[Study protocol and code](docs/BOUNDARY.md) for a signed logit correction
with predicted contour support, a learned image-level amplitude and an
absolute-magnitude-matched control. This is an optional experimental model.

[Results for 30 full-network fits](docs/BOUNDARY.md#completed-experiment).
Across six paired seeds, mean BF2 was 0.48551 for Boundary and
0.47486 for Uniform. The paired difference was +0.01066
(95% t interval [+0.00116, +0.02015], two-sided exact
signed-rank p = 0.03125, 6/6 positive pairs).
The result supports a spatial effect relative to Uniform. The previous architecture and the variant with no band loss both scored higher on average.

## Learned texture retention

[The 224-pixel paired protocol](docs/RETENTION.md) separates the learned
image-level strength from spatial variation. It constrains the mean insertion
coefficient, the texture multiplier and the retained absolute texture per stage.
The controls include both bare and width-matched multiplicative attention.
The new operator is optional. The default reference configuration is unchanged.
[Completed study](docs/RETENTION.md#completed-paired-study) with 30 full fits.
The constrained operator preserved the three same-input quantities within
tolerance. NC4K Sα was 0.766668 versus 0.766675 for learned uniform
recovery (six paired seeds, exact p = 0.84375). The study did
not demonstrate an accuracy advantage for spatial redistribution.

## Local spatial reverse attention

The [end-to-end study](docs/SPATIAL.md) compares local routing, an image-wise mean
and insertion from paired starts. It includes a separate RAPM-only reference,
five fixed-weight interventions, strength-matched controls, three external
checkpoints and synchronized timing. The six-pair primary NC4K comparison
did not establish an advantage for local routing (Sα difference +0.00177,
two-sided exact p = 0.09375). The ResNet-18 configuration is optional.

## Scale-adaptive fusion

An optional foreground-area rule mixes reverse-guidance insertion and matched
multiplication before one shared convolution. The [experiment guide](docs/SCALE.md)
covers matched controls, training, fixed-weight interventions, four evaluation sets,
external checkpoint scoring and separate full-network configurations. The original
default is unchanged. This is an experimental variant with no assumed accuracy gain.

## Quick start

Use Python 3.10+ and install PyTorch for your device. From the repository root run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/selftest.py --size 96
python tools/train.py --cfg configs/terpnet_cod.json --dry
python tools/verify_deploy.py
```

## Choose the measurement

| Question | Entry point |
|---|---|
| Does channel order matter with the same grouped kernels? | [Paired heads and end-to-end comparisons](REPRODUCE.md) |
| Does the entire combination beat the RAPM-only variant? | [Factorial controls](docs/COMPARISONS.md) |
| Can repeated guidance be folded into one input? | [Conversion and validation](terpnet/deploy.py) |
| How long does one model forward take? | [Synchronized timing](tools/profile.py) |
| Which results can be compared? | [Model card](docs/MODEL_CARD.md) |

The standard graph contains 20,807,865 parameters. For evaluation,
`terpnet.deploy.for_inference(model)` removes unused outputs and combines repeated response
kernels into a single channel. The resulting copy contains 17,287,817 parameters.
Load a trained state dictionary **before** conversion. Check equivalence with
`python tools/verify_deploy.py --ckpt runs/example/last.pth` for your weights.

## Data and experiments

For a full training job use either `TrainDataset` and `TestDataset`, or `Train` and `Test`.

```text
data/COD/
  Train/{Imgs,GT}/
  Test/{CAMO,COD10K,NC4K}/{Imgs,GT}/
```

```bash
python experiments/queue.py --list --only main rapm gate order --seeds 0 1
python experiments/queue.py --run --data data/COD --device cuda --only main --seeds 0
```

Change the device to `mps` for Apple silicon or `cpu` as needed. The queue audits exact
file duplicates before training, with held-out data taking priority. See
[the replication guide](REPRODUCE.md) for the separate frozen-feature diagnostic,
statistical analysis, benchmark CLI and limitations.

## Citation and license

Cite the software using [CITATION.cff](CITATION.cff) and include the commit used.
Licensed under the [MIT license](LICENSE). Data and external models retain their own terms.

## Funding

This work was supported by research grants PL2025G035 and 2026-MYBSKY-052.
