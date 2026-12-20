"""Local reverse guidance computed once from the incoming enhanced texture."""
import torch
from torch.nn import functional as F

SPATIAL_MODES = ("spatial", "spatial_mean", "spatial_shift", "spatial_no_texture",
                 "spatial_no_uncertainty", "spatial_no_range")


def local_gate(texture, reverse, mode="spatial"):
    """Return the multiplication weight. No label, positional grid or batch statistic."""
    if mode not in SPATIAL_MODES:
        raise ValueError(f"Invalid spatial mode {mode}")
    if texture.ndim != 4 or reverse.shape != texture[:, :1].shape:
        raise ValueError("Texture and reverse map must be spatially aligned")
    p = 1 - reverse
    # Pool only valid pixels, avoiding a zero-padding contrast at image borders.
    mu = F.avg_pool2d(texture, 3, stride=1, padding=1, count_include_pad=False)
    residual = (texture - mu).abs().mean(dim=1, keepdim=True)
    level = (texture.abs() + mu.abs()).mean(dim=1, keepdim=True)
    contrast = (residual / (level + 1e-6)).clamp(0, 1)
    uncertain = 4 * p * reverse
    span = F.max_pool2d(p, 3, 1, 1) + F.max_pool2d(-p, 3, 1, 1)
    if mode == "spatial_no_uncertainty":
        uncertain = torch.zeros_like(p)
    if mode == "spatial_no_range":
        span = torch.zeros_like(p)
    reliability = (1 + contrast) * 0.5
    if mode == "spatial_no_texture":
        reliability = torch.ones_like(p)
    support = uncertain + (1 - uncertain) * span
    weight = (1 - support * reliability).clamp(0, 1)
    if mode == "spatial_mean":
        return weight.mean((-2, -1), keepdim=True)
    if mode == "spatial_shift":
        return weight.roll((p.shape[-2] // 2, p.shape[-1] // 2), dims=(-2, -1))
    return weight
