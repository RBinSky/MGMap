"""End-to-end MGMap model glue."""
from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from mgmap.registry import MODELS, BACKBONES, HEADS, build_from_cfg


@MODELS.register_module()
class MGMap(nn.Module):
    def __init__(self, backbone: Dict | None = None, head: Dict | None = None):
        super().__init__()
        self.backbone = build_from_cfg(backbone or {"type": "SimpleBackbone"}, BACKBONES)
        head_cfg = head or {"type": "MapHead"}
        self.head = build_from_cfg(head_cfg, HEADS)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        feats = self.backbone(batch["img"].unsqueeze(0))
        points, logits = self.head(feats)
        if self.training:
            return self.head.loss(points, logits, batch)
        return {"points": points.detach(), "logits": logits.detach()}
