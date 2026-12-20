# Which comparison answers which question?

| Arm | Change to the full reference | Interpretation |
|---|---|---|
| full | Default | TEM, three RAPM stages and grouped fusion |
| gate | `rapm_mode=multiply_matched` | Gates each group and appends its gated mean, retaining the input width and convolution parameter count |
| contiguous | `git_interleave=false` | Changes channel order alone, retaining kernels, groups, activations and residual |
| rapm_only | `use_tem=false`, `use_git=false` | Keeps RAPM with the plain fusion block |
| tem_rapm | `use_git=false` | Tests the complete grouped fusion block against plain fusion |
| rapm_git | `use_tem=false` | Tests removal of TEM |

In the gate control the extra channel is a linear summary of the gated features.
Width and convolution FLOPs match, while the input parameterization and elementwise work differ.
Use `rapm_mode=multiply` for an ordinary narrower gate. Plain fusion changes multiple
operations and cannot establish an effect of channel order alone.

In the default RAPM every group gets the same response R before a **dense** convolution.
The response contribution is the convolution of R with the sum of its channel kernels.
A single appended R therefore represents the same function after remapping weights.
Training with repeated channels may still change the updates. This identity does not
apply to arbitrary grouped convolutions or to multiplication by R.

With RAPM present, the interaction is full − TEM/RAPM − RAPM/GIT + RAPM-only.
Calculate it inside each seed. A positive interaction need not imply that the full
model beats each reduced variant. Compare each relevant pair directly.

The gradient label is derived from binary masks. Thresholds 0.3, 0.5 and 0.7 are
identical on such inputs. A derivative-kernel change or turning off the loss is an
informative control. See [the protocols](../REPRODUCE.md).
