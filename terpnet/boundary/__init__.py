"""Boundary-conditioned signed texture recovery for a single-pass TERPNet."""
import torch
from torch import nn
from torch.nn import functional as F

from ..terpnet import TERPNet, TERPNetConfig

ARMS = ("boundary", "uniform", "prior", "auxiliary", "unsupervised")
REFINED = ("boundary", "uniform", "unsupervised")
INTERVENTIONS = ("off", "uniform", "shift", "fixed", "no_detail")


def mean(x):
    return x.mean((-2, -1), keepdim=True)


def high_pass(x):
    return x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)


def band(y):
    """Two-sided radius-two boundary. Padding is excluded from both extrema."""
    return F.max_pool2d(y, 5, 1, 2) + F.max_pool2d(-y, 5, 1, 2)


def correction(edge, signed, strength, mode):
    """Match the absolute logit correction on the same input in uniform/shift."""
    if mode == "off":
        return torch.zeros_like(signed)
    if mode == "fixed":
        strength = torch.full_like(strength, 2.)
    if mode == "uniform":
        weight = mean(edge*signed.abs()) / mean(signed.abs()).clamp_min(1e-8)
    elif mode == "shift":
        displaced = edge.roll((edge.shape[-2]//2, edge.shape[-1]//2), (-2, -1))
        # Preserve L1 while keeping the signed detail field at its true location.
        denom = mean(displaced*signed.abs())
        scaled = displaced * (mean(edge*signed.abs()) / denom.clamp_min(1e-8))
        weight = torch.where(denom > 1e-8, scaled, edge)
    elif mode in ("boundary", "unsupervised", "fixed", "no_detail"):
        weight = edge
    else:
        raise ValueError(mode)
    return strength * weight * signed


class BoundaryTERPNet(TERPNet):
    """Full encoder, texture and segmentation paths. Ground truth is loss-only."""
    def __init__(self, cfg, arm):
        if arm not in ARMS or cfg.texture_stride != 4 or cfg.rapm_mode != "retention":
            raise ValueError("Expected an R18 retention study arm with texture stride four")
        super().__init__(cfg)
        self.arm = arm
        if arm != "prior":
            # Each stride-four cell keeps all 16 subpixel luminance residuals.
            self.detail = nn.Sequential(
                nn.Conv2d(2*cfg.cg + 17, 24, 3, padding=1, bias=False),
                nn.BatchNorm2d(24), nn.ReLU(),
                nn.Conv2d(24, 24, 3, padding=1, bias=False),
                nn.BatchNorm2d(24), nn.ReLU())
            self.edge = nn.Conv2d(24, 16, 1)
        if arm in REFINED:
            self.signed = nn.Conv2d(24, 16, 1)
            self.amplitude = nn.Parameter(torch.zeros(4))

    def fields(self, x, texture, logits, no_detail=False):
        gray = x.mean(1, keepdim=True)
        rgb_residual = F.pixel_unshuffle(high_pass(gray), 4)
        local = high_pass(texture)
        if no_detail:
            rgb_residual, local = torch.zeros_like(rgb_residual), torch.zeros_like(local)
        p = F.avg_pool2d(logits.sigmoid(), 4)
        h = self.detail(torch.cat((texture, local, rgb_residual, p), 1))
        edge_logits = F.pixel_shuffle(self.edge(h), 4)
        if self.arm == "auxiliary":
            return {"edge_logits": edge_logits}
        signed = F.pixel_shuffle(self.signed(h), 4).tanh()
        edge = edge_logits.sigmoid()
        u = mean(4*p*(1-p))
        descriptors = torch.cat((torch.ones_like(u), mean(edge), u, mean(signed.abs())), 1)
        strength = 4 * (descriptors*self.amplitude.view(1, 4, 1, 1)).sum(1, keepdim=True).sigmoid()
        return dict(edge_logits=edge_logits, signed=signed, strength=strength)

    def forward(self, x, interventions=()):
        if interventions and (self.training or self.arm != "boundary" or
                              not set(interventions).issubset(INTERVENTIONS)):
            raise ValueError("Interventions require a fitted boundary model in eval mode")
        if any(d % 32 for d in x.shape[-2:]):
            raise ValueError("Use spatial dimensions divisible by 32")
        out = super().forward(x)
        if self.arm == "prior":
            return out
        base = out["logits"]
        fields = self.fields(x, out["texture"], base)
        out.update(fields)
        if self.arm in REFINED:
            out["base"] = base
            for mode in (self.arm, *interventions):
                f = self.fields(x, out["texture"], base, True) if mode == "no_detail" else fields
                delta = correction(f["edge_logits"].sigmoid(), f["signed"], f["strength"], mode)
                out["logits" if mode == self.arm else mode] = base + delta
        return out


def build(cfg, arm):
    return BoundaryTERPNet(TERPNetConfig(**cfg["model"]), arm)
