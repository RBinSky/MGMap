"""Simplified loss implementations mirroring MGMap configs."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from mgmap.registry import LOSSES


def _reduce_mean(x: torch.Tensor) -> torch.Tensor:
    return x.mean() if x.numel() > 0 else x.new_tensor(0.0)


@LOSSES.register_module()
class PtsL1Loss(nn.Module):
    def __init__(self, loss_weight: float = 1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(pred, target) * self.loss_weight


@LOSSES.register_module()
class SimpleLoss(nn.Module):
    def __init__(self, pos_weight: float = 1.0, loss_weight: float = 1.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(pos_weight))
        self.loss_weight = loss_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(logits, targets.float(), pos_weight=self.pos_weight)
        return loss * self.loss_weight


@LOSSES.register_module()
class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6, loss_weight: float = 1.0):
        super().__init__()
        self.eps = eps
        self.loss_weight = loss_weight

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        preds = torch.sigmoid(preds)
        num = 2 * (preds * targets).sum(dim=1)
        den = preds.sum(dim=1) + targets.sum(dim=1) + self.eps
        loss = 1 - num / den
        return _reduce_mean(loss) * self.loss_weight
