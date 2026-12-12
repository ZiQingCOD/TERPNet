"""Section 2.4 -- Reverse-Attention Positioning Module (RAPM).

Three sub-blocks, exactly as Figure 3:

1. **Reverse attention**  ``R_1^G = 1 - sigma(P^G)``                     (Eq. 2)
2. **Grouped insertion**  ``U_{i+1} = GC({T_{i,1},R_1}, ..., {T_{i,m},R_1})``
   followed by a 3x3 compression -> ``T_{i+1}``                          (Eq. 3-4)
3. **Residual refinement** ``R_{i+1} = R_1 + T_{i+1}``, ``C^G = R_{i+1} + P^G``
                                                                         (Eq. 5)

Rationale: the guidance signal ``R_1`` is **inserted**
between channel groups instead of being multiplied onto the candidate features.
Multiplication couples every channel to the same scalar gate and compounds the
coarse prediction's errors across stages; insertion keeps the guidance additive
and gives the following 3x3 convolution an independent channel to attend to.

``R_1`` is computed once per stage-group from the *same* coarse prediction
``P^G``, so the reverse response does not drift (``R_{i+1}`` is a *readout*, not
the next input).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .ops import SplitConcat, reverse_attention

__all__ = ["RAPM", "RAPMStream"]


class RAPM(nn.Module):
    """One stage of the cascade (one circle of Figure 1)."""

    def __init__(self, ch, m=4, k=3, mode="insert"):
        super().__init__()
        self.m = m
        self.gsc = SplitConcat(ch, m=m, k=k, mode=mode)

    def forward(self, t, r):
        """``(T_i, R_1) -> T_{i+1}`` with the residual of Eq.(5)."""
        return t + self.gsc(t, r)


class RAPMStream(nn.Module):
    """``(T_1^G, P^G) -> (C^G, R, T)``.

    Parameters
    ----------
    stages : int
        Number of RAPM circles (the reported model uses 3).
    m : int
        Channel groups ``m_i`` used by ``GS(.)``; ``ch % m == 0`` is required.
    """

    def __init__(self, ch=32, m=4, stages=3, mode="insert"):
        super().__init__()
        self.stages = nn.ModuleList([RAPM(ch, m=m, mode=mode) for _ in range(stages)])

    def forward(self, t1, p):
        # p may be at a different resolution than the texture stream
        if p.shape[-2:] != t1.shape[-2:]:
            p = nn.functional.interpolate(p, size=t1.shape[-2:],
                                          mode="bilinear", align_corners=False)
        r = reverse_attention(p)              # Eq.(2)  R_1^G
        t = t1
        for stage in self.stages:             # Eq.(3)-(5)  i = 1..stages
            t = stage(t, r)
        c = r + t + p                         # Eq.(5)  C^G = R_{i+1} + P^G
        return c, r, t
