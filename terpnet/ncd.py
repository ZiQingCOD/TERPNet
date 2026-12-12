"""Section 2.6 -- Neighbor Connection Decoder (NCD) and the coarse head.

``P^C = NCD(T_3^T, T_4^T, T_5^T)``                                        (Eq. 10)

The decoder walks *up* the pyramid and only ever combines neighbouring levels
(hence "neighbor connection"): ``T_5 -> T_4 -> T_3``.  No long-range skip and no
dilated context -- the context is expected to arrive through ``T_i^T`` already,
which is why the decoder can stay this small.

The *same* decoder class, instantiated separately, runs on the semantic pyramid
to produce the coarse camouflage prediction ``P^G`` that RAPM inverts (Eq. 2).
``P^G`` is therefore a learned coarse localisation, supervised only indirectly
through ``P^C``; it is not a thresholded copy of the final map.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import ConvBR

__all__ = ["NCD", "CoarseHead"]


class NCD(nn.Module):
    """Neighbour-connection decoder over three pyramid levels.

    Parameters
    ----------
    channels : sequence of 3 ints
        ``(C_3, C_4, C_5)`` of the incoming features.
    mid : int
        Working width.
    out_ch : int
        ``1`` for a mask map.
    deep : bool
        Emit auxiliary logits at the ``/16`` and ``/32`` fusion points (v2 deep
        supervision; off in the configuration used in the paper).
    """

    def __init__(self, channels, mid=64, out_ch=1, deep=False):
        super().__init__()
        c3, c4, c5 = [int(c) for c in channels]
        self.deep = deep
        self.up5 = ConvBR(c5, mid, 1)
        self.fuse4 = ConvBR(c4 + mid, mid, 3)
        self.fuse3 = ConvBR(c3 + mid, mid, 3)
        self.head = nn.Conv2d(mid, out_ch, 1)
        if deep:
            self.aux5 = nn.Conv2d(mid, out_ch, 1)
            self.aux4 = nn.Conv2d(mid, out_ch, 1)

    def forward(self, t3, t4, t5):
        """Returns ``(logits at the t3 resolution, [aux logits])``."""
        x = self.up5(t5)
        x = self.fuse4(torch.cat([F.interpolate(x, size=t4.shape[-2:], mode="bilinear",
                                               align_corners=False), t4], dim=1))
        aux5 = self.aux5(F.interpolate(x, size=t5.shape[-2:], mode="bilinear",
                                       align_corners=False)) if self.deep else None
        aux4 = self.aux4(x) if self.deep else None
        x = self.fuse3(torch.cat([F.interpolate(x, size=t3.shape[-2:], mode="bilinear",
                                               align_corners=False), t3], dim=1))
        logits = self.head(x)
        return logits, [a for a in (aux4, aux5) if a is not None]


class CoarseHead(NCD):
    """``P^G`` head: the NCD applied to ``f_3, f_4, f_5`` with a narrow width."""

    def __init__(self, sem_channels, mid=32):
        super().__init__(sem_channels, mid=mid, out_ch=1, deep=False)

    def forward(self, t3, t4, t5):                   # logits only
        return super().forward(t3, t4, t5)[0]
