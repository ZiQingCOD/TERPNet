# Model card — TERPNet

## Overview

TERPNet is a two-stream convolutional detector for camouflaged object detection. A lightweight
texture encoder, supervised during training by an object-level gradient label, is refined by a cascade
of reverse-attention positioning stages; the refined texture representation is fused with three levels
of an EfficientNet pyramid by channel-interleaved grouped fusion and decoded by a neighbor-connection
decoder into a binary mask.

- **Task**: binary camouflage segmentation (object vs. background)
- **Input**: RGB image; the reported configuration uses 352×352
- **Output**: single-channel mask logits at the input resolution
- **Parameters**: 20.8 M
- **Cost**: 11.3 GFLOPs at 352×352, batch 1
- **Training regime**: fully supervised, RGB only, one training run on 1,000 CAMO + 3,040 COD10K images

## Intended use

Research on camouflaged and concealed object segmentation, and as a compact baseline at the
lightweight end of the accuracy/cost frontier. Reported numbers are benchmark values on CAMO, COD10K
and NC4K.

## Out-of-scope use

Safety-critical decisions without independent validation; domains whose statistics differ from the
benchmarks (medical, aerial, underwater, night-time thermal, video); any use requiring calibrated
confidence, since the model outputs logits without uncertainty estimation and was not tested for
distribution shift.

## Training data

CAMO (1,000 train), COD10K (3,040 train). Evaluation: CAMO-Test (250), COD10K-Test (2,026), NC4K
(4,121). All are public research datasets of natural images containing animals and manufactured
objects. No personal data, no human subjects.

## Evaluation

Metrics: MAE, S_alpha (α = 0.5), E_phi (adaptive threshold 2·mean), F_beta^w (β = 0.3). The metric code
reproduces `py_sod_metrics` 1.7.1 to machine precision.

Reported (single run): S_alpha 0.847 / 0.826 / 0.859, E_phi 0.907 / 0.900 / 0.916,
F_beta^w 0.780 / 0.704 / 0.795, MAE 0.055 / 0.031 / 0.040 on CAMO / COD10K / NC4K.

## Known limitations

- Single training run per configuration; margins of a few thousandths of a point are not interpreted.
- The COD10K S_alpha of the "Base + RAPM" ablation exceeds that of the full model; unexplained.
- The insertion-versus-multiplication comparison is reported in Appendix B of the paper as a controlled
  probe on a synthetic task: the direction favours insertion under corrupted coarse predictions but is
  not statistically established. See `docs/COMPARISONS.md`.
- Gradient-label construction uses one threshold and one derivative operator; no sensitivity study.
- Inference speed not reported; parameters and FLOPs are hardware-independent, FPS is not.
- Trained and evaluated on RGB natural images only.

## Ethical considerations

The benchmarks are public research datasets. The method is generic segmentation; the authors are not
aware of a dual-use concern beyond that of any object-detection model. No demographic attributes are
modelled or predicted.

## Maintenance

Issues and questions: please open an issue in the repository. The configuration used in the paper is
`configs/terpnet_cod.json`; changes to that file should be accompanied by an updated table in
`REPRODUCE.md`.
