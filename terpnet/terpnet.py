"""TERPNet: Texture Enhancement and Reverse-Attention Positioning Network.

Top-level assembly of the architecture (Figure 1 of the paper)

    Input ──► TextureEncoder ──► TEM ──► RAPM x3 ──► (+) ──┐
                │                                          ├─► GIT ─► NCD ─► P^C
                └─► EfficientNet ─► f3,f4,f5 ─► CoarseHead ─► P^G ─┘

This is the released reference architecture. Historical checkpoint results
are separate from measurements made with this code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import EfficientNetBackbone, TextureEncoder, ResidualPyramid
from .git import GIT
from .ncd import CoarseHead, NCD
from .rapm import RAPMStream
from .retention import RETENTION_MODES, RetentionStream
from .tem import TEM

__all__ = ["TERPNet", "TERPNetConfig"]


@dataclass
class TERPNetConfig:
    # ---- semantic branch ------------------------------------------------ #
    backbone: str = "b0"
    width_mult: float = 1.0
    sem_indices: Sequence[int] = (3, 4, 5)
    # ---- texture branch ------------------------------------------------- #
    texture_width: int = 64          # internal width of the texture encoder
    texture_stride: int = 4          # 4 -> X^G at H/4, aligned with P^G after resize
    cg: int = 32                     # C_g, channels of the texture stream
    tem_mid: int = 32                # 32 per branch (Section 2.3)
    tem_branches: int = 4
    # ---- RAPM ----------------------------------------------------------- #
    rapm_groups: int = 4             # m_i
    rapm_stages: int = 3             # number of circles in Figure 1
    rapm_mode: str = "insert"        # insert | multiply | multiply_matched | concat_tail
    grad_thr: float = 0.5            # gradient-label binarisation threshold
    grad_kernel: str = "sobel"       # "sobel" | "prewitt" | "scharr"
    # ---- GIT ------------------------------------------------------------ #
    git_interleave: bool = True
    git_groups: int = 4              # N
    git_kernels: Sequence[int] = (1, 3, 5)
    git_dilations: Sequence[int] = (1, 1, 1)
    # ---- decoder -------------------------------------------------------- #
    ncd_mid: int = 64
    coarse_mid: int = 32
    # ---- optional extensions (off = the configuration used in the paper) -- #
    use_tem: bool = True              # ablation switch
    use_rapm: bool = True             # ablation switch
    use_git: bool = True              # ablation switch
    deep_supervision: bool = False
    wavelet: bool = False
    iterative: int = 1               # >1 re-runs RAPM+GIT with an updated P^G
    dropout: float = 0.0


class HaarHighPass(nn.Module):
    """Parameter-free Haar high-pass cue (v2).

    Texture in camouflage is high-frequency energy relative to a local mean.
    A fixed 2x2 Haar detail decomposition (LH / HL / HH) applied per channel
    gives the texture encoder an explicitly band-passed input, which helps on
    low-contrast COD subsets and adds **zero** parameters.
    """

    def __init__(self):
        super().__init__()
        k = torch.tensor([[[[1., 1.], [-1., -1.]]],     # horizontal detail
                          [[[1., -1.], [1., -1.]]],     # vertical detail
                          [[[1., -1.], [-1., 1.]]]]) / 2.0  # diagonal detail
        # depthwise over the 3 input channels: (out=3, in/groups=1, 2, 2)
        self.register_buffer("w", k, persistent=False)

    def forward(self, x):
        d = F.conv2d(x, self.w.to(x.dtype), stride=2, groups=3)  # (B,3,H/2,W/2)
        detail = d.abs().mean(1, keepdim=True)
        detail = F.interpolate(detail, size=x.shape[-2:], mode="bilinear",
                               align_corners=False)
        return torch.cat([x, detail], dim=1)


class PlainFusion(nn.Module):
    """``concat + 3x3 conv`` fusion used as the GIT-off ablation baseline.

    It mirrors the parameter budget of one GIT level closely enough for the
    module-present / module-absent comparison and performs no interleaving, so
    the texture channels reach the fusion kernel as a contiguous block.
    """

    def __init__(self, cg, ci):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cg + ci, ci, 3, padding=1, bias=False),
            nn.BatchNorm2d(ci), nn.ReLU(inplace=True))

    def forward(self, cg, fi):
        if cg.shape[-2:] != fi.shape[-2:]:
            cg = F.interpolate(cg, size=fi.shape[-2:], mode="bilinear", align_corners=False)
        return self.body(torch.cat([cg, fi], dim=1))


class TERPNet(nn.Module):
    def __init__(self, cfg: TERPNetConfig | None = None, **kw):
        super().__init__()
        cfg = cfg or TERPNetConfig(**kw)
        self.cfg = cfg

        if cfg.backbone == "resnet18":
            if cfg.width_mult != 1 or tuple(cfg.sem_indices) != (3, 4, 5):
                raise ValueError("ResNet-18 uses native width and levels 3 to 5")
            self.sem = ResidualPyramid()
        else:
            self.sem = EfficientNetBackbone(cfg.backbone, cfg.width_mult, cfg.sem_indices)
        self.sem_ch: List[int] = list(self.sem.out_channels)     # [C3, C4, C5]

        in_ch = 4 if cfg.wavelet else 3
        self.wavelet = HaarHighPass() if cfg.wavelet else nn.Identity()
        self.texture = TextureEncoder(width=cfg.texture_width, out_ch=cfg.cg,
                                      stride=cfg.texture_stride)
        if cfg.wavelet:                                          # adapt first conv
            self.texture.stem1 = nn.Sequential(
                nn.Conv2d(in_ch, cfg.texture_width // 2, 3, 2, 1, bias=False),
                nn.BatchNorm2d(cfg.texture_width // 2), nn.ReLU(inplace=True))

        self.tem = TEM(cfg.cg, mid=cfg.tem_mid, n_branch=cfg.tem_branches) \
            if cfg.use_tem else nn.Identity()
        self.coarse = CoarseHead(self.sem_ch, mid=cfg.coarse_mid)
        stream = RetentionStream if cfg.rapm_mode in RETENTION_MODES else RAPMStream
        self.rapm = stream(cfg.cg, m=cfg.rapm_groups, stages=cfg.rapm_stages,
                           mode=cfg.rapm_mode) if cfg.use_rapm else None
        self.git = GIT(cfg.cg, tuple(self.sem_ch), n=cfg.git_groups,
                       kernels=tuple(cfg.git_kernels),
                       dilations=tuple(cfg.git_dilations), interleave=cfg.git_interleave) if cfg.use_git else None
        self.plain = nn.ModuleList([PlainFusion(cfg.cg, c) for c in self.sem_ch]) \
            if not cfg.use_git else None
        self.ncd = NCD(tuple(self.sem_ch), mid=cfg.ncd_mid,
                       deep=cfg.deep_supervision)
        # Eq.(5) uses C^G as a C_g-channel feature while Eq.(12) compares C^G with
        # the single-channel gradient label Z^G.  Those two roles are split here:
        # ``texture`` = C_g-channel feature for GIT, ``texture_map`` = C^G map.
        self.texture_head = nn.Conv2d(cfg.cg, 1, 1)
        self.drop = nn.Dropout2d(cfg.dropout) if cfg.dropout else nn.Identity()

    # ------------------------------------------------------------------ #
    def forward(self, x):
        size = x.shape[-2:]
        f3, f4, f5 = self.sem(x)                       # semantic pyramid
        xg = self.texture(self.wavelet(x))             # X^G
        t1 = self.tem(xg)                              # T_1^G
        pg = self.coarse(f3, f4, f5)                   # P^G

        cg = t1
        if self.rapm is not None:
            for it in range(self.cfg.iterative):       # optional iterative refinement
                cg, r, t = self.rapm(cg, pg)
                if it + 1 < self.cfg.iterative:        # update the coarse map
                    step = torch.sigmoid(self.texture_head(cg)) - 0.5
                    pg = pg + F.interpolate(step, size=pg.shape[-2:],
                                            mode="bilinear", align_corners=False)

        if self.git is not None:
            ts = self.git(cg, [f3, f4, f5])            # T_3^T, T_4^T, T_5^T
        else:                                          # ablation: no interleaving
            ts = [p(cg, f) for p, f in zip(self.plain, (f3, f4, f5))]
        logits, aux = self.ncd(*(self.drop(t) for t in ts))                    # P^C
        out = {
            "logits": F.interpolate(logits, size=size, mode="bilinear",
                                    align_corners=False),
            "aux": [F.interpolate(a, size=size, mode="bilinear",
                                  align_corners=False) for a in aux],
            "coarse": pg,                        # P^G, supervised implicitly
            "texture": cg,                       # C^G feature (C_g channels)
            "texture_map": self.texture_head(cg),  # C^G map (1 channel)
        }
        return out

    # ------------------------------------------------------------------ #
    def param_groups(self, base_lr=1e-4, backbone_mult=0.1):
        """Discriminative learning rates: pretrained stream trains 10x slower."""
        bb, rest = [], []
        for n, p in self.named_parameters():
            (bb if n.startswith("sem.") else rest).append(p)
        return [{"params": bb, "lr": base_lr * backbone_mult},
                {"params": rest, "lr": base_lr}]

    def grad_label(self, mask):
        """Build the training-time gradient label with this model's settings."""
        from .backbone import gradient_label
        return gradient_label(mask, thr=self.cfg.grad_thr, kernel=self.cfg.grad_kernel)

    def n_params(self, trainable_only=True):
        ps = self.parameters()
        return sum(p.numel() for p in ps if (p.requires_grad or not trainable_only))
