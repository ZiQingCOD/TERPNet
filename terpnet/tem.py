"""Section 2.3 -- Texture-Enhancement Module (TEM).

Four parallel dilated-residual branches ``b_1..b_4`` plus a shortcut::

    b_i : 1x1 (->32)  ->  asym((2i-1)x1, 1x(2i-1))  ->  3x3, dilation = 2i-1
    T_1^G = ReLU( 3x3( concat_i b_i(x) ) + x )

Why it works
------------
* ``dilation = 2i-1`` grows the effective receptive field geometrically
  (3, 7, 11, 15 for i = 1..4 with a 3x3 kernel) without a matching FLOP growth,
  which is the DeepLab "atrous" argument applied to texture;
* the ``(2i-1)x(2i-1)`` square kernel is factorised into ``(2i-1)x1`` and
  ``1x(2i-1)``, so a 7x7 branch costs ``14`` instead of ``49`` multiplies per
  pixel per channel;
* because the four dilations are concatenated *before* the 3x3 compression, the
  fusion network itself decides how much weight each scale of intensity
  variation receives, instead of a fixed average.

Implementation note: ``(2i-1)x(2i-1)`` for i=1 is ``1x1`` (no-op factorisation),
for i=2 it is ``3x3``, i=3 ``5x5``, i=4 ``7x7``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .ops import AsymConv, ConvBR

__all__ = ["TEM"]


class _DilatedBranch(nn.Module):
    """``b_i`` of Figure 2."""

    def __init__(self, cin, mid, i):
        super().__init__()
        k = 2 * i - 1
        d = 2 * i - 1
        self.reduce = nn.Conv2d(cin, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.asym = AsymConv(mid, mid, k)
        self.bn2 = nn.BatchNorm2d(mid)
        self.dil = nn.Conv2d(mid, mid, 3, padding=d, dilation=d, bias=False)
        self.bn3 = nn.BatchNorm2d(mid)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.act(self.bn1(self.reduce(x)))
        y = self.act(self.bn2(self.asym(y)))
        y = self.act(self.bn3(self.dil(y)))
        return y


class TEM(nn.Module):
    """``X^G -> T_1^G`` (Eq. 2.3 text, Figure 2)."""

    def __init__(self, ch=32, mid=32, n_branch=4, groups=1):
        super().__init__()
        self.branches = nn.ModuleList([_DilatedBranch(ch, mid, i + 1)
                                       for i in range(n_branch)])
        self.compress = nn.Conv2d(n_branch * mid, ch, 3, padding=1,
                                  groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = torch.cat([b(x) for b in self.branches], dim=1)
        y = self.act(self.bn(self.compress(y)) + x)
        return y
