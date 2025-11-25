"""Very small assigner mimicking Hungarian matching behavior."""
from __future__ import annotations

from typing import List, Tuple

import torch

from mgmap.registry import ASSIGNERS


@ASSIGNERS.register_module()
class NaiveAssigner:
    """Assign each prediction to the closest ground-truth point by L2 distance."""

    def __init__(self):
        pass

    def __call__(self, pred_points: torch.Tensor, gt_points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if gt_points.numel() == 0:
            return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
        dists = torch.cdist(pred_points, gt_points)
        # Greedy assignment for simplicity
        gt_indices = dists.argmin(dim=1)
        pred_indices = torch.arange(pred_points.size(0), device=pred_points.device)
        return pred_indices, gt_indices
