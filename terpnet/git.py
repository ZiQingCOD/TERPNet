"""Section 2.5 -- Gradient-Induced Transformation module (GIT).

``GIT`` fuses the texture stream ``C^G`` with every retained semantic level
``f_3, f_4, f_5``.  For each level ``i``::

    q_i      = periodic_rearrange(C^G, f_i, N)          (Eq. 6)
    B_i^r    = GroupedMap_r(q_i)          r = 1,2,3     (Eq. 7-8)
    T_i^T    = f_i + B_i^1 + B_i^2 + B_i^3              (Eq. 9)

Why it is *not* FPN / not a residual block
------------------------------------------
* FPN concatenates or adds a top-down map of the same dimensionality; it has no
  mechanism that keeps a 32-channel texture response alive next to a 320-channel
  semantic response, because the 3x3 fusion kernel simply learns to ignore it.
* ``periodic_rearrange`` interleaves the two sources at channel granularity, so
  **every** group ``Y_i^n`` contains both texture and semantic channels.  The
  grouped nonlinear maps ``F_r^n`` then operate inside a *mixed* subspace.
* three branches with different kernel sizes/dilations (``r = 1,2,3``) provide
  the multi-receptive-field mapping that a single 3x3 has to learn from scratch.
* the final ``+ f_i`` is a residual of *equal dimensionality* (Eq. 9 requires the
  projection to match ``C_i``), so gradients reach ``C^G`` unchanged.

Note on the name: "gradient-induced" refers to the upstream object-level
gradient supervision of the texture stream, not to a gradient image supplied at
inference time (Section 2.5, second paragraph).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .ops import GroupedMap, periodic_rearrange, upsample_like

__all__ = ["GIT", "GITLevel"]


class GITLevel(nn.Module):
    """Multi-source grouped fusion at one semantic level."""

    def __init__(self, cg, ci, n=4, kernels=(1, 3, 5), dilations=(1, 1, 1),
                 acts=("relu", "gelu", "silu")):
        super().__init__()
        self.n = n
        self.align = nn.Conv2d(cg, (cg // n) * n, 1, bias=False) if cg % n else nn.Identity()
        cin = (cg // n) * n + ci
        assert cin % n == 0, f"Cg+Ci={cin} must be divisible by N={n}"
        self.branches = nn.ModuleList([
            GroupedMap(cin, ci, n, k=k, d=d, act=a)
            for k, d, a in zip(kernels, dilations, acts)
        ])
        self.post = nn.Sequential(nn.BatchNorm2d(ci), nn.ReLU(inplace=True))

    def forward(self, cg, fi):
        if cg.shape[-2:] != fi.shape[-2:]:
            cg = upsample_like(cg, fi)
        cg = self.align(cg)
        q = periodic_rearrange(cg, fi, self.n)        # Eq.(6)
        out = fi
        for br in self.branches:                       # Eq.(7)-(9)
            out = out + br(q)
        return self.post(out)


class GIT(nn.Module):
    """``([C^G, f_3, f_4, f_5]) -> [T_3^T, T_4^T, T_5^T]``."""

    def __init__(self, cg=32, sem_channels=(40, 80, 192), n=4,
                 kernels=(1, 3, 5), dilations=(1, 1, 1)):
        super().__init__()
        self.levels = nn.ModuleList([
            GITLevel(cg, ci, n=n, kernels=kernels, dilations=dilations)
            for ci in sem_channels
        ])

    def forward(self, cg, feats):
        return [lvl(cg, f) for lvl, f in zip(self.levels, feats)]
