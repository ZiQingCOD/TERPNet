"""Feature extraction: the lightweight texture encoder and the EfficientNet
semantic pyramid (Section 2.2).

The texture stream carries *local intensity variation*; the semantic stream
carries *context*.  Keeping them in two different networks is what allows the
gradient supervision of Eq.(12) to act on the texture stream only, without
perturbing the pretrained ImageNet semantics.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import ConvBR

__all__ = ["TextureEncoder", "EfficientNetBackbone", "gradient_label"]


# --------------------------------------------------------------------------- #
# texture encoder
# --------------------------------------------------------------------------- #
class _ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.act(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return self.act(x + y)


class TextureEncoder(nn.Module):
    """Lightweight, randomly initialised encoder producing ``X^G``.

    Design constraints:

    * "lightweight and can be inserted without changing the semantic backbone"
      -> fully convolutional, no pretraining, << 1 % of total parameters;
    * its output resolution is set by ``stride`` (default 4) so that the reverse
      attention response ``R^G`` is spatially compatible with ``T_1^G``.

    Layout: ``stem(s2) -> stem(s2) -> 2 x residual -> 1x1 proj``.  The first 3x3
    layers can trivially represent Sobel/DoG-like operators, which is exactly the
    property exploited by the MSE gradient loss of Eq.(12).
    """

    def __init__(self, width=64, out_ch=32, stride=4):
        super().__init__()
        assert stride in (2, 4, 8)
        self.stem1 = ConvBR(3, width // 2, 3, s=2)
        if stride == 2:
            self.stem2 = nn.Identity()
            self.res1 = _ResBlock(width // 2)
            self.res2 = _ResBlock(width // 2)
            cin = width // 2
        else:
            self.stem2 = ConvBR(width // 2, width, 3, s=2)
            self.res1 = _ResBlock(width)
            self.res2 = _ResBlock(width)
            cin = width
        self.proj = ConvBR(cin, out_ch, 1)

    def forward(self, x):
        x = self.stem1(x)
        x = self.stem2(x)
        x = self.res1(x)
        x = self.res2(x)
        return self.proj(x)


# --------------------------------------------------------------------------- #
# EfficientNet semantic backbone (dependency-free re-implementation)
# --------------------------------------------------------------------------- #
class _SE(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        hid = max(8, ch // r)
        self.fc1 = nn.Conv2d(ch, hid, 1)
        self.fc2 = nn.Conv2d(hid, ch, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))
        return x * s


class _MBConv(nn.Module):
    """Inverted residual + squeeze-excitation (EfficientNet building block)."""

    def __init__(self, cin, cout, k=3, s=1, e=6, se=0.25):
        super().__init__()
        mid = int(round(cin * e))
        self.use_res = (s == 1 and cin == cout)
        layers = []
        if e != 1:
            layers += [nn.Conv2d(cin, mid, 1, bias=False),
                       nn.BatchNorm2d(mid),
                       nn.SiLU(inplace=True)]
        layers += [nn.Conv2d(mid, mid, k, s, k // 2, groups=mid, bias=False),
                   nn.BatchNorm2d(mid),
                   nn.SiLU(inplace=True)]
        if se:
            layers += [_SE(mid, int(round(1 / se)))]
        layers += [nn.Conv2d(mid, cout, 1, bias=False),
                   nn.BatchNorm2d(cout)]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        y = self.body(x)
        return x + y if self.use_res else y


_EFF_CFG = {  # Tan & Le, Table 1: width, depth
    "b0": (1.0, 1.0), "b1": (1.0, 1.1), "b2": (1.1, 1.2),
    "b3": (1.2, 1.4), "b4": (1.4, 1.8),
}


def _w(ch, coef):
    return int(max(8, round(ch * coef / 8) * 8))


class EfficientNetBackbone(nn.Module):
    """EfficientNet encoder exposing the 5-level pyramid ``F_1..F_5``.

    Level strides are ``(2, 4, 8, 16, 32)``.  ``out_indices=(3, 4, 5)`` follows
    Section 2.2 ("the three highest levels ... contain the richest scene
    semantics"); the returned list is therefore ``[f_3, f_4, f_5]`` with channel
    tuple :attr:`out_channels`.
    """

    def __init__(self, variant="b0", width_mult=1.0, out_indices=(3, 4, 5)):
        super().__init__()
        w, d = _EFF_CFG[variant.lower()]
        w *= width_mult
        c = lambda x: _w(x, w)                                   # noqa: E731
        rep = lambda r: max(1, int(math.ceil(r * d)))             # noqa: E731

        # (kernel, stride, in, out, expand, repeats, se)
        spec = [
            (3, 1, 32, 16, 1, 1, 0.25),
            (3, 2, 16, 24, 6, 2, 0.25),
            (5, 2, 24, 40, 6, 2, 0.25),
            (3, 2, 40, 80, 6, 3, 0.25),
            (5, 1, 80, 112, 6, 3, 0.25),
            (5, 2, 112, 192, 6, 4, 0.25),
            (3, 1, 192, 320, 6, 1, 0.25),
        ]
        self.stem = ConvBR(3, c(32), 3, s=2)                       # /2
        stages, chan = [], []
        for k, s, ci, co, e, r, se in spec:
            ci, co = c(ci), c(co)
            blocks = [_MBConv(ci, co, k, s, e, se)]
            blocks += [_MBConv(co, co, k, 1, e, se) for _ in range(r - 1)]
            stages.append(nn.Sequential(*blocks))
            chan.append(co)
        self.stages = nn.ModuleList(stages)
        # pyramid level -> index into `chan` (level 1 = /2 ... level 5 = /32)
        self.level_of_stage = {1: 0, 2: 1, 3: 2, 4: 3, 5: 5}
        self._pyramid_ch = {lv: chan[st] for lv, st in self.level_of_stage.items()}
        self.out_indices = tuple(out_indices)
        self.proj = nn.ModuleDict({str(lv): ConvBR(ch, ch, 1)
                                   for lv, ch in self._pyramid_ch.items()})
        self.out_channels = tuple(self._pyramid_ch[lv] for lv in self.out_indices)
        self.init_weights()

    # ------------------------------------------------------------------ #
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        feats, x = {}, self.stem(x)
        stage2level = {v: k for k, v in self.level_of_stage.items()}
        for si, stage in enumerate(self.stages):
            x = stage(x)
            if si in stage2level:
                lv = stage2level[si]
                feats[lv] = self.proj[str(lv)](x)
        return [feats[lv] for lv in self.out_indices]


def load_imagenet_weights(backbone, path=None):
    """Optional ImageNet initialisation hook.

    Either drop in a ``timm``/``torchvision`` state-dict for the same variant
    (recommended for publication numbers) or train from scratch.  Mismatched keys
    are reported instead of being silently ignored.
    """
    if path is None:
        return backbone
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("state_dict", sd)
    missing, unexpected = backbone.load_state_dict(sd, strict=False)
    print(f"[backbone] {path}: {len(missing)} missing / {len(unexpected)} unexpected keys")
    return backbone


# --------------------------------------------------------------------------- #
# object-level gradient label  (Z^G of Eq.(12))
# --------------------------------------------------------------------------- #
def gradient_label(mask: torch.Tensor, thr: float = 0.5,
                   kernel: str = "sobel") -> torch.Tensor:
    """Derive the training-time gradient label ``Z^G`` from the GT mask ``Z^C``.

    1. threshold the (soft) mask at ``thr`` (default 0.5) -> binary object support;
    2. Sobel/Prewitt/Scharr magnitude of that support -> ``|grad Z|``;
    3. per-image normalisation to ``[0, 1]``.

    The label is the gradient *of the object*, not of the image, so the texture
    branch learns "where the object silhouette is" (object-level rather than
    intensity-level supervision).  At test time ``C^G`` is predicted from the
    image alone; no gradient label is used.
    """
    z = (mask > thr).float()
    if kernel == "sobel":
        base = [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]
    elif kernel == "prewitt":
        base = [[-1., 0., 1.], [-1., 0., 1.], [-1., 0., 1.]]
    elif kernel == "scharr":
        base = [[-3., 0., 3.], [-10., 0., 10.], [-3., 0., 3.]]
    else:
        raise ValueError(f"unknown gradient kernel: {kernel}")
    kx = torch.tensor(base, device=mask.device, dtype=mask.dtype).view(1, 1, 3, 3)
    kt = kx.transpose(-1, -2)
    zp = F.pad(z, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(zp, kx)
    gy = F.conv2d(zp, kt)
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
    mag = mag / (mag.amax(dim=(2, 3), keepdim=True) + 1e-6)
    return mag.clamp(0, 1)
