"""Shared operators for TERPNet.

Every primitive here maps 1:1 onto a symbol of the paper, so the
implementation can be audited against the equations:

    Eq.(2)  reverse attention            -> :func:`reverse_attention`
    Eq.(3)  GS(.)  channel split         -> :func:`channel_split`
    Eq.(4)  GC(.)  grouped insertion     -> :func:`grouped_insert`
    Eq.(5)  GSC(.) split-concat block    -> :class:`SplitConcat`
    Eq.(6)  periodic rearrangement       -> :func:`periodic_rearrange`
    Eq.(7)/(8) grouped nonlinear map     -> :class:`GroupedMap`
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scale import SCALE_MODES, mix_inputs, route_weight
from .spatial import SPATIAL_MODES, local_gate

__all__ = [
    "ConvBR",
    "AsymConv",
    "channel_split",
    "grouped_insert",
    "SplitConcat",
    "periodic_rearrange",
    "GroupedMap",
    "reverse_attention",
    "upsample_like",
]


# --------------------------------------------------------------------------- #
# basic blocks
# --------------------------------------------------------------------------- #
class ConvBR(nn.Module):
    """Conv2d -> BatchNorm -> ReLU (the ``ConvBR`` of Section 2.2)."""

    def __init__(self, cin, cout, k=3, s=1, p=None, d=1, g=1, act=True):
        super().__init__()
        if p is None:
            p = d * (k - 1) // 2
        self.conv = nn.Conv2d(cin, cout, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class AsymConv(nn.Module):
    """Factorised ``(2i-1) x (2i-1)`` kernel of TEM (Section 2.3).

    ``k x k`` is replaced by ``k x 1`` followed by ``1 x k``; the receptive field
    is unchanged for a separable response and the cost drops from ``k^2`` to
    ``2k`` multiplies per pixel.
    """

    def __init__(self, cin, cout, k, **kw):
        super().__init__()
        self.k = k
        if k == 1:
            self.body = nn.Conv2d(cin, cout, 1, bias=False, **kw)
        else:
            self.body = nn.Sequential(
                nn.Conv2d(cin, cout, (k, 1), padding=(k // 2, 0), bias=False, **kw),
                nn.Conv2d(cout, cout, (1, k), padding=(0, k // 2), bias=False, **kw),
            )

    def forward(self, x):
        return self.body(x)


# --------------------------------------------------------------------------- #
# Eq.(2) reverse attention
# --------------------------------------------------------------------------- #
def reverse_attention(p: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    """``R = 1 - sigmoid(P)``.

    ``P`` is the coarse prediction ``P^G``; ``R`` is the complementary
    *non-target* response used to drive the positioning stages.  The inversion is
    elementwise and spatially aligned with ``P`` (``ones_like`` in Eq.(2)).
    """
    return 1.0 - torch.sigmoid(p) - eps


# --------------------------------------------------------------------------- #
# Eq.(3) GS(.) : channel split
# --------------------------------------------------------------------------- #
def channel_split(x: torch.Tensor, m: int):
    """``{T_1, ..., T_m} <- GS(T)``; returns ``m`` tensors of ``C/m`` channels."""
    assert x.shape[1] % m == 0, f"channels {x.shape[1]} not divisible by m={m}"
    return list(torch.chunk(x, m, dim=1))


# --------------------------------------------------------------------------- #
# Eq.(4) GC(.) : grouped insertion + periodic concatenation
# --------------------------------------------------------------------------- #
def grouped_insert(groups, r: torch.Tensor, mode: str = "insert"):
    """``U <- GC({T_1, R}, ..., {T_m, R})``.

    ``R`` (1 channel) is *appended to every group* instead of being multiplied
    into the candidate features.  All copies of R are identical.
    See deploy.fold_response for the equivalent dense single-copy convolution.
    """
    assert r.shape[1] == 1, "R^G is a single-channel response map"
    outs = []
    for g in groups:
        if g.shape[-2:] != r.shape[-2:]:
            r = F.interpolate(r, size=g.shape[-2:], mode="bilinear", align_corners=False)
        if mode == "insert":
            # Eq. (4): the response becomes one extra channel of the group.
            outs.append(g)
            outs.append(r)
        elif mode == "multiply_matched":
            # Append a linear summary, so the gate has the same convolution
            # width without access to an independent copy of the response.
            gated = g * r
            outs.extend((gated, gated.mean(dim=1, keepdim=True)))
        elif mode == "multiply":
            # Baseline used by multiplicative reverse attention (PraNet-style):
            # the response gates the group and adds no channel.
            outs.append(g * r)
        elif mode == "concat_tail":
            # Ablation baseline: the response is appended once, after all groups.
            outs.append(g)
        else:
            raise ValueError(f"unknown insertion mode: {mode}")
    if mode == "concat_tail":
        return torch.cat(outs + [r], dim=1)
    return torch.cat(outs, dim=1)


class SplitConcat(nn.Module):
    """``GSC(T, R; m)`` -> split, insert ``R`` periodically, concat, fuse."""

    def __init__(self, ch, m=4, k=3, mode="insert"):
        super().__init__()
        self.m = m
        self.mode = mode
        extra = m if mode in SCALE_MODES + SPATIAL_MODES else {"insert": m, "multiply_matched": m, "multiply": 0, "concat_tail": 1}[mode]
        self.fuse = ConvBR(ch + extra, ch, k)

    def forward(self, t, r, gate=None):
        if self.mode in SCALE_MODES + SPATIAL_MODES:
            if gate is None:
                gate = (local_gate(t, r, self.mode) if self.mode in SPATIAL_MODES
                        else route_weight(r, self.mode))
            return self.fuse(mix_inputs(t, r, gate, self.m))
        u = grouped_insert(channel_split(t, self.m), r, mode=self.mode)
        return self.fuse(u)


# --------------------------------------------------------------------------- #
# Eq.(6) periodic rearrangement  (texture / semantic interleaving)
# --------------------------------------------------------------------------- #
def periodic_rearrange(a: torch.Tensor, b: torch.Tensor, n: int):
    """Interleave two feature maps channel-wise into ``n`` multi-source groups.

    ``q = [Y^1; ...; Y^n]`` where group ``Yn`` receives ``Cg/n`` texture and
    ``Ci/n`` semantic channels.  Compared with ``cat([a, b])`` followed by
    ``chunk``, every group now sees *both* sources, so the grouped nonlinear maps
    of Eq.(7) are genuinely multi-source.
    """
    ca, cb = a.shape[1], b.shape[1]
    ra, rb = ca // n, cb // n
    if ca % n:
        raise ValueError(f"texture channels {ca} not divisible by n={n}")
    if cb % n:
        raise ValueError(f"semantic channels {cb} not divisible by n={n}")
    parts = []
    for i in range(n):
        parts.append(a[:, i * ra:(i + 1) * ra])
        parts.append(b[:, i * rb:(i + 1) * rb])
    return torch.cat(parts, dim=1)


# --------------------------------------------------------------------------- #
# Eq.(7)/(8) grouped nonlinear mapping
# --------------------------------------------------------------------------- #
class GroupedMap(nn.Module):
    """One sub-branch ``F_r`` of GIT.

    ``F_r`` acts inside every group independently (parameters ``omega_r^n`` are
    shared inside a group, distinct across groups), therefore it is implemented
    as a grouped convolution with ``groups=n``.  ``k`` and the activation differ
    per branch ``r`` so that the three branches explore different subspaces.
    """

    def __init__(self, cin, cout, n, k=1, d=1, act="relu"):
        super().__init__()
        assert cin % n == 0 and cout % n == 0
        p = d * (k - 1) // 2
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, k, padding=p, dilation=d, groups=n, bias=False),
            nn.BatchNorm2d(cout),
            {"relu": nn.ReLU(inplace=True),
             "gelu": nn.GELU(),
             "silu": nn.SiLU(inplace=True)}[act],
        )

    def forward(self, q):
        return self.body(q)


def upsample_like(x: torch.Tensor, ref: torch.Tensor, mode="bilinear"):
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F.interpolate(x, size=ref.shape[-2:], mode=mode, align_corners=False)
