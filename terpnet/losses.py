"""Section 2.7 -- objective.

``L_C    = L_IoU^w + L_BCE^w``                                            (Eq. 11)
``L_all  = L_MSE(C^G, Z^G) + L_C(P^C, Z^C)``                              (Eq. 12)

* ``L_IoU^w``  : region-level constraint, weighted by the usual
  ``1 + 5 * |mean(1 - Z^C)|`` foreground prior so that object-sparse masks are
  not drowned out;
* ``L_BCE^w``  : pixel-level constraint with the same weight;
* ``L_MSE``    : binds the texture stream ``C^G`` to the *object-level gradient*
  label ``Z^G``.  ``Z^G`` exists only at training time (``gradient_label``), so
  this term shapes the representation without leaking an edge map at inference.

v2 additions (``boundary_weight > 0``): a soft-Dice on the gradient map, which
is scale invariant and therefore complements the pixel-averaged MSE term on
thin structures.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["weighted_bce", "weighted_iou", "dice_loss", "TERPNetLoss"]


def weighted_bce(pred_logits, gt, eps=1e-6):
    """``L_BCE^w`` of Eq.(11)."""
    gt = (gt > 0.5).float()
    w = 1 + 5 * torch.abs(F.avg_pool2d(gt, 31, 1, 15) - 1)
    bce = F.binary_cross_entropy_with_logits(pred_logits, gt, reduction="none")
    return (w * bce).mean()


def weighted_iou(pred_logits, gt, eps=1e-6):
    """``L_IoU^w`` of Eq.(11) (a.k.a. soft Jaccard)."""
    gt = (gt > 0.5).float()
    pred = torch.sigmoid(pred_logits)
    w = 1 + 5 * torch.abs(F.avg_pool2d(gt, 31, 1, 15) - 1)
    inter = (pred * gt * w).sum(dim=(2, 3))
    union = ((pred + gt - pred * gt) * w).sum(dim=(2, 3))
    return (1 - (inter + eps) / (union + eps)).mean()


def dice_loss(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred) if pred.shape == target.shape else pred
    num = 2 * (pred * target).sum(dim=(2, 3))
    den = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return (1 - (num + eps) / (den + eps)).mean()


class TERPNetLoss(nn.Module):
    """Total objective of TERPNet.

    Parameters
    ----------
    grad_weight : float
        Weight of the object-level gradient term (``lambda`` in Eq. 12; the
        paper uses 1).
    boundary_weight : float
        v2: extra soft-Dice on ``C^G`` (0 reproduces Eq. 12 exactly).
    deep_supervision : bool
        If the model emits auxiliary logits, supervise them with 0.5 / 0.25.
    """

    def __init__(self, grad_weight=1.0, boundary_weight=0.0,
                 deep_supervision=False, seg_weight=1.0, coarse_weight=0.0):
        super().__init__()
        self.coarse_w = coarse_weight
        self.grad_w = grad_weight
        self.bnd_w = boundary_weight
        self.deep = deep_supervision
        self.seg_w = seg_weight

    def forward(self, out: Dict, gt: torch.Tensor,
                grad_gt: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        main = weighted_iou(out["logits"], gt) + weighted_bce(out["logits"], gt)
        loss = self.seg_w * main
        logs = {"seg": main.detach()}

        if self.coarse_w:
            coarse = out["coarse"]
            target = F.interpolate(gt.float(), size=coarse.shape[-2:], mode="area")
            bce = F.binary_cross_entropy_with_logits(coarse, target)
            loss = loss + self.coarse_w * bce
            logs["coarse"] = bce.detach()

        if self.deep and out.get("aux"):
            aux_l = 0.0
            for i, a in enumerate(out["aux"]):
                w = 0.5 if i == 0 else 0.25
                aux_l = aux_l + w * (weighted_iou(a, gt) + weighted_bce(a, gt))
            loss = loss + aux_l
            logs["aux"] = aux_l.detach()

        if grad_gt is not None and self.grad_w > 0:
            cg = out.get("texture_map", out["texture"])
            g = grad_gt
            if cg.shape[-2:] != g.shape[-2:]:
                g = F.interpolate(g, size=cg.shape[-2:], mode="bilinear",
                                  align_corners=False)
            # Eq. 12, first term: MSE between C^G and Z^G (C^G is a response map,
            # so it is pushed through a sigmoid before the L2 comparison).
            mse = F.mse_loss(torch.sigmoid(cg), g)
            loss = loss + self.grad_w * mse
            logs["grad"] = mse.detach()
            if self.bnd_w > 0:
                d = dice_loss(torch.sigmoid(cg), (g > 0.3).float())
                loss = loss + self.bnd_w * d
                logs["bnd"] = d.detach()
        logs["total"] = loss.detach()
        return {"loss": loss, "logs": logs}
