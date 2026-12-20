"""Separate image-level recovery from spatial redistribution of texture.

The controlled quantities refer to the input of a single fusion convolution,
conditional on the incoming texture. They do not constrain its output.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .rapm import RAPM
from .spatial import local_gate

RETENTION_MODES = ("retention", "retention_uniform", "retention_fixed")
INTERVENTIONS = ("uniform", "shift", "unprojected", "fixed", "multiply")


def avg(x):
    return x.mean((-2, -1), keepdim=True)


def remove(x, basis):
    """Subtract the projection. A constant (zero centered) basis is harmless."""
    return x - basis * (avg(x * basis) / avg(basis.square()).clamp_min(1e-12))


def redistribute(score, p, magnitude, strength):
    """Bounded residual orthogonal to 1, P, and P * mean_c |X| per sample.

    Gram-Schmidt uses spatial means. The second basis uses the actual stage
    input, so the L1 constraint is re-established at every stage.
    """
    u = p - avg(p)
    mass = p * magnitude
    v = remove(mass - avg(mass), u)
    residual = remove(remove(score - avg(score), u), v)
    # Recenter to limit the effect of roundoff on nearly constant maps.
    residual = residual - avg(residual)
    bound = residual.abs().amax((-2, -1), keepdim=True).clamp_min(.05)
    return strength + strength * (1-strength) * (residual / bound)


def mix_texture(x, r, a, strength, groups):
    """Use a spatial map on texture only and the scalar on the extra channel."""
    b, c, h, w = x.shape
    blocks = x.reshape(b, groups, c // groups, h, w)
    g = r + a * (1-r)
    texture = blocks * g.unsqueeze(2)
    tail = r * (strength + (1-strength) * blocks.mean(2))
    return torch.cat((texture, tail.unsqueeze(2)), dim=2).flatten(1, 2)


class RetentionStream(nn.Module):
    """Learn the fraction recovered above multiplicative reverse attenuation."""
    def __init__(self, ch, m, stages, mode):
        super().__init__()
        if mode not in RETENTION_MODES or ch % m or stages < 1:
            raise ValueError("Invalid retention configuration")
        self.mode, self.groups = mode, m
        self.stages = nn.ModuleList(RAPM(ch, m=m, mode="multiply_matched") for _ in range(stages))
        # Explicit constants leave the RNG stream of the common layers unchanged.
        if mode != "retention_fixed":
            self.controller = nn.Parameter(torch.tensor([math.log(.2/.8), 0., 0., 0.]))

    def strength(self, p, score):
        if self.mode == "retention_fixed":
            return torch.full_like(avg(p), .2)
        features = torch.cat((torch.ones_like(avg(p)), avg(p), avg(4*p*(1-p)), avg(score)), 1)
        return (self.controller.view(1, 4, 1, 1) * features).sum(1, keepdim=True).sigmoid()

    def forward(self, t1, logits, intervention=None, trace=None):
        if intervention is not None and (self.training or self.mode != "retention"
                                         or intervention not in INTERVENTIONS):
            raise ValueError("Intervene only on a fitted spatial model in evaluation mode")
        if logits.shape[-2:] != t1.shape[-2:]:
            logits = F.interpolate(logits, size=t1.shape[-2:], mode="bilinear", align_corners=False)
        r = 1 - logits.sigmoid()
        p = 1 - r
        score = 1 - local_gate(t1, r)
        s = self.strength(p, score)
        if intervention == "fixed":
            s = torch.full_like(s, .2)
        elif intervention == "multiply":
            s = torch.zeros_like(s)
        if intervention == "shift":
            score = score.roll((score.shape[-2]//2, score.shape[-1]//2), (-2, -1))
        x = t1
        for stage in self.stages:
            mag = x.abs().mean(1, keepdim=True)
            if self.mode == "retention_uniform" or intervention in ("uniform", "multiply"):
                a = s
            elif intervention == "unprojected":
                z = score - avg(score)
                a = s + s*(1-s)*z/z.abs().amax((-2, -1), keepdim=True).clamp_min(.05)
            else:
                a = redistribute(score, p, mag, s)
            if trace is not None:
                trace.append((p, mag, s, a.expand_as(p)))
            x = x + stage.gsc.fuse(mix_texture(x, r, a, s, self.groups))
        return r + x + logits, r, x
