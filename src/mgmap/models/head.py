"""Simplified MGMap dense head."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn

from mgmap.registry import HEADS, LOSSES, TRANSFORMERS, ASSIGNERS, build_from_cfg


@HEADS.register_module()
class MapHead(nn.Module):
    def __init__(
        self,
        embed_dims: int = 128,
        num_queries: int = 50,
        num_points: int = 20,
        num_classes: int = 3,
        transformer: Dict | None = None,
        loss_pts: Dict | None = None,
        loss_cls: Dict | None = None,
        assigner: Dict | None = None,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_points = num_points
        self.num_classes = num_classes

        self.query_embed = nn.Embedding(num_queries, embed_dims)
        self.transformer = build_from_cfg(transformer or {"type": "IdentityTransformer", "embed_dims": embed_dims}, TRANSFORMERS)
        self.fc_points = nn.Linear(embed_dims, num_points * 2)
        self.fc_logits = nn.Linear(embed_dims, num_classes)

        self.loss_pts = build_from_cfg(loss_pts or {"type": "PtsL1Loss", "loss_weight": 1.0}, LOSSES)
        self.loss_cls = build_from_cfg(loss_cls or {"type": "SimpleLoss", "pos_weight": 1.0, "loss_weight": 1.0}, LOSSES)
        self.assigner = build_from_cfg(assigner or {"type": "NaiveAssigner"}, ASSIGNERS)

    def forward(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # feats: [B, C]
        B = feats.size(0)
        query = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        hidden = self.transformer(query, feats.unsqueeze(1))
        points = self.fc_points(hidden).view(B, -1, self.num_points, 2)
        logits = self.fc_logits(hidden)
        return points, logits

    def loss(self, points: torch.Tensor, logits: torch.Tensor, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        gt_points = batch["gt_points"].unsqueeze(0).expand(points.size(0), -1, -1)
        gt_labels = batch["gt_labels"].unsqueeze(0).expand(logits.size(0), -1)
        pred_indices, gt_indices = self.assigner(points[0, :, 0], gt_points[0])
        if pred_indices.numel() == 0:
            return {"loss_pts": points.sum() * 0, "loss_cls": logits.sum() * 0}
        matched_points = points[0, pred_indices, 0]
        matched_gt = gt_points[0, gt_indices]
        pts_loss = self.loss_pts(matched_points, matched_gt)

        # Build one-hot targets for matched classes
        matched_labels = gt_labels[0, gt_indices]
        cls_target = torch.zeros_like(logits[0])
        cls_target[torch.arange(pred_indices.numel()), matched_labels] = 1
        cls_loss = self.loss_cls(logits[0], cls_target)
        return {"loss_pts": pts_loss, "loss_cls": cls_loss}
