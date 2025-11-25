"""Minimal CNN backbone used for the standalone MGMap skeleton."""
from __future__ import annotations

import torch
from torch import nn

from mgmap.registry import BACKBONES


@BACKBONES.register_module()
class SimpleBackbone(nn.Module):
    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, out_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        return feats.flatten(1)
