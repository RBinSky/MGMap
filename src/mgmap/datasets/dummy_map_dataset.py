"""A tiny synthetic dataset that mimics MGMap inputs.

This dataset yields dictionaries with image tensors, target polylines, and
metadata. It is intentionally small so smoke tests can run quickly without
external data.
"""
from __future__ import annotations

from typing import Dict, List

import torch
from torch.utils.data import Dataset

from mgmap.registry import DATASETS


@DATASETS.register_module()
class DummyMapDataset(Dataset):
    """Return randomly generated samples for training or inference."""

    def __init__(self, length: int = 8, num_points: int = 20, num_classes: int = 3):
        self.length = length
        self.num_points = num_points
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Simulate a single RGB image and line annotations encoded as points.
        image = torch.rand(3, 64, 64)
        points = torch.rand(self.num_points, 2)
        cls = torch.randint(0, self.num_classes, (self.num_points,))
        return {
            "img": image,
            "gt_points": points,
            "gt_labels": cls,
        }
