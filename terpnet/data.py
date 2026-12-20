"""Data pipeline for CAMO / COD10K / NC4K.

Two directory conventions are supported:

1. the single-root convention used by most COD releases::

       root/
         TrainDataset/{Imgs, GT}/
         TestDataset/CAMO/{Imgs, GT}/
         TestDataset/COD10K/{Imgs, GT}/
         TestDataset/NC4K/{Imgs, GT}/

2. an explicit ``(image_dir, mask_dir)`` pair per split, which also covers any
   arbitrary layout (see ``configs/*.json``).

Augmentation follows Section 3.2: colour jitter, random crop, random rotation,
random flip.  Evaluation uses resize-to-352 (no crop) -- the COD protocol -- and
optionally flip-TTA (off by default because it changes comparability with the
published tables).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = ["CODList", "build_list", "train_transform", "eval_transform",
           "discover_pairs", "TRAIN_MEAN", "TRAIN_STD"]

TRAIN_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
TRAIN_STD = np.array([0.229, 0.224, 0.225], np.float32)
_IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# --------------------------------------------------------------------------- #
# I/O (PIL only)
# --------------------------------------------------------------------------- #
def _read_rgb(path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), np.uint8)


def _read_mask(path):
    from PIL import Image
    with Image.open(path) as im:
        return (np.asarray(im.convert("L"), np.uint8) > 127).astype(np.float32)


def _resize(arr, size, is_mask=False):
    from PIL import Image
    if is_mask:
        im = Image.fromarray((arr * 255).astype(np.uint8), mode="L")
        im = im.resize((size[1], size[0]), Image.NEAREST)
        return (np.asarray(im) > 127).astype(np.float32)
    im = Image.fromarray(arr, mode="RGB").resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(im, np.uint8)


# --------------------------------------------------------------------------- #
# transforms
# --------------------------------------------------------------------------- #
@dataclass
class TrainCfg:
    size: int = 352
    scale_range: Tuple[float, float] = (0.75, 1.25)
    rotation: float = 10.0
    hflip: float = 0.5
    vflip: float = 0.0
    jitter: Tuple[float, float, float, float] = (0.1, 0.1, 0.1, 0.02)  # b,c,s,h
    multi_scale: Tuple[int, ...] = ()   # e.g. (320,352,384) for scale-robust training


def _random_rotate(img, gt, deg):
    from PIL import Image
    h, w = gt.shape
    im = Image.fromarray(img).rotate(deg, resample=Image.BILINEAR, expand=False)
    g = Image.fromarray((gt * 255).astype(np.uint8), mode="L").rotate(
        deg, resample=Image.NEAREST, expand=False)
    img = np.asarray(im, np.uint8)
    gt = (np.asarray(g) > 127).astype(np.float32)
    if img.shape[:2] != (h, w):                       # pad-or-crop back
        img = _resize(img, (h, w)); gt = _resize(gt, (h, w), is_mask=True)
    return img, gt


def _color_jitter(img, b, c, s, h):
    x = img.astype(np.float32) / 255.
    if b:
        x = x + random.uniform(-b, b)
    if c:
        m = x.mean(axis=(0, 1), keepdims=True)
        x = (x - m) * (1 + random.uniform(-c, c)) + m
    if s:
        g = x.mean(axis=2, keepdims=True)
        x = g + (x - g) * (1 + random.uniform(-s, s))
    if h:
        # cheap hue rotation in RGB (approx.): blend towards the max channel
        d = random.uniform(-h, h)
        x = x * (1 - abs(d)) + x[..., [1, 2, 0]] * abs(d)
    return np.clip(x, 0, 1) * 255.


def train_transform(img, gt, cfg: TrainCfg):
    size = cfg.size
    # Batch-level scales are selected in the engine, after collation.
    s = random.uniform(*cfg.scale_range)
    h, w = img.shape[:2]
    nh, nw = max(size, int(round(h * s))), max(size, int(round(w * s)))
    img = _resize(img, (nh, nw))
    gt = _resize(gt, (nh, nw), is_mask=True)

    if cfg.rotation:
        img, gt = _random_rotate(img, gt, random.uniform(-cfg.rotation, cfg.rotation))
    if random.random() < cfg.hflip:
        img, gt = img[:, ::-1], gt[:, ::-1]
    if random.random() < cfg.vflip:
        img, gt = img[::-1], gt[::-1]

    if img.shape[0] < size or img.shape[1] < size:
        pad = ((0, max(0, size - img.shape[0])), (0, max(0, size - img.shape[1])), (0, 0))
        img = np.pad(img, pad, mode="reflect")
        gt = np.pad(gt, pad[:2], mode="reflect")
    y0 = random.randint(0, img.shape[0] - size)
    x0 = random.randint(0, img.shape[1] - size)
    img = img[y0:y0 + size, x0:x0 + size]
    gt = gt[y0:y0 + size, x0:x0 + size]

    img = _color_jitter(img, *cfg.jitter)
    x = (img.astype(np.float32) / 255. - TRAIN_MEAN) / TRAIN_STD
    return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
            torch.from_numpy(np.ascontiguousarray(gt[None])))


def eval_transform(img, gt, size=352):
    img = _resize(img, (size, size))
    gt = _resize(gt, (size, size), is_mask=True)
    x = (img.astype(np.float32) / 255. - TRAIN_MEAN) / TRAIN_STD
    return (torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))),
            torch.from_numpy(np.ascontiguousarray(gt[None])))


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
def discover_pairs(img_dir: str, mask_dir: str) -> List[Tuple[str, str]]:
    assert os.path.isdir(img_dir), f"missing image dir: {img_dir}"
    assert os.path.isdir(mask_dir), f"missing mask dir: {mask_dir}"
    names = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir)
             if f.lower().endswith(_IMG_EXT)}
    pairs = []
    for f in os.listdir(mask_dir):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in _IMG_EXT:
            continue
        if stem in names:
            pairs.append((os.path.join(img_dir, names[stem]),
                          os.path.join(mask_dir, f)))
    pairs.sort()
    assert pairs, f"no (image, mask) pairs found in {img_dir} / {mask_dir}"
    return pairs


def build_list(root: str, split: str) -> List[Tuple[str, str]]:
    """Resolve the standard COD release layout to a list of pairs."""
    tr = "TrainDataset" if os.path.isdir(os.path.join(root, "TrainDataset")) else "Train"
    tr_img = os.path.join(root, tr, "Imgs")
    tr_gt = os.path.join(root, tr, "GT")
    if split.lower() in ("train", "trainset"):
        return discover_pairs(tr_img, tr_gt)
    te = "TestDataset" if os.path.isdir(os.path.join(root, "TestDataset")) else "Test"
    te = os.path.join(root, te, split)
    return discover_pairs(os.path.join(te, "Imgs"), os.path.join(te, "GT"))


class CODList(Dataset):
    """Returns ``(image, mask, meta)`` (train) or ``(image, mask, name)`` (eval)."""

    def __init__(self, pairs, train=False, cfg: TrainCfg | None = None, size=352,
                 flip_tta=False):
        self.pairs, self.train, self.size = pairs, train, size
        self.cfg = cfg or TrainCfg(size=size)
        self.flip_tta = flip_tta

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img, gt = _read_rgb(ip), _read_mask(mp)
        if self.train:
            x, y = train_transform(img, gt, self.cfg)
        else:
            x, y = eval_transform(img, gt, self.size)
        if self.flip_tta:
            x = torch.stack([x, torch.flip(x, dims=[2]), torch.flip(x, dims=[1])])
            return x, y, os.path.basename(ip)
        return x, y, os.path.basename(ip)
