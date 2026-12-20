"""Evaluation-only conversion of the released TERPNet. Load the checkpoint first."""
from copy import deepcopy

import torch
from torch import nn

from .backbone import EfficientNetBackbone
from .ops import SplitConcat


@torch.no_grad()
def fold_response(layer: SplitConcat):
    """Replace m identical response inputs of a dense convolution by one.

    W * [T1,R,...,Tm,R] = sum_i W_Ti * Ti + (sum_i W_Ri) * R.
    This preserves inference, not optimization dynamics or parameter penalties.
    """
    if layer.mode != "insert" or layer.fuse.conv.groups != 1:
        raise ValueError("Expected insertion followed by an ungrouped convolution")
    conv = layer.fuse.conv
    m = layer.m
    blocks = conv.weight.reshape(conv.out_channels, m, -1, *conv.kernel_size)
    texture = blocks[:, :, :-1].flatten(1, 2)
    response = blocks[:, :, -1].sum(1, keepdim=True)
    weight = torch.cat((texture, response), dim=1)
    folded = deepcopy(layer)
    folded.mode = "concat_tail"
    folded.fuse.conv.in_channels = weight.size(1)
    folded.fuse.conv.weight = nn.Parameter(weight, requires_grad=False)
    return folded.eval()


@torch.no_grad()
def for_inference(model):
    """Return an independent eval copy, dropping unused semantic outputs and tail."""
    result = deepcopy(model).eval()
    sem = result.sem
    if isinstance(sem, EfficientNetBackbone):
        used = {i: sem.level_of_stage[i] for i in sem.out_indices}
        sem.stages = sem.stages[:max(used.values()) + 1]
        sem.level_of_stage = used
        sem.proj = nn.ModuleDict({str(i): sem.proj[str(i)] for i in used})
    if result.rapm is not None and result.cfg.rapm_mode == "insert":
        for stage in result.rapm.stages:
            stage.gsc = fold_response(stage.gsc)
        result.cfg.rapm_mode = "concat_tail"
    return result.requires_grad_(False)
