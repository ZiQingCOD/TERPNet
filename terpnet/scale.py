"""Foreground fraction routes between two matched inputs of a single convolution."""
import torch

SCALE_MODES = ("scale_adaptive", "scale_fixed", "scale_inverse")


def route_weight(reverse, mode="scale_adaptive"):
    """Per-image, differentiable gate fraction. No labels, batch statistics or hard bins."""
    if reverse.ndim != 4 or reverse.shape[1] != 1:
        raise ValueError("Expected a B x 1 x H x W reverse map")
    area = (1 - reverse).mean(dim=(-2, -1), keepdim=True)
    if mode == "scale_fixed":
        return torch.full_like(area, 0.5)
    if mode not in ("scale_adaptive", "scale_inverse"):
        raise ValueError(f"Unknown scale mode {mode}")
    area_sq = area.square()
    gate = area_sq / (area_sq + 0.01)
    return 1 - gate if mode == "scale_inverse" else gate


def mix_inputs(t, reverse, gate, groups):
    """Interpolate [T_j,R] and [R*T_j,mean_c(R*T_j)] groupwise, before fusion."""
    b, c, h, w = t.shape
    if (groups <= 0 or c % groups or reverse.shape != (b, 1, h, w)
            or gate.shape not in ((b, 1, 1, 1), (b, 1, h, w))):
        raise ValueError("Incompatible group count, response or routing shape")
    blocks = t.reshape(b, groups, c // groups, h, w)
    scale = 1 - gate + gate * reverse
    texture = blocks * scale.unsqueeze(2)
    tail = reverse * (1 - gate + gate * blocks.mean(dim=2))
    return torch.cat([texture, tail.unsqueeze(2)], dim=2).flatten(1, 2)
