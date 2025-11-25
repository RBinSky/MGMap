"""Position-guided mask patch refinement (PG-MPR) module extracted from MGMap."""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F


class BasicConv2d(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.LeakyReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class ProcessNet(nn.Module):
    """Single 1x1 convolution for refining concatenated patch features."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv_reduce = nn.Conv2d(in_channels, out_channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_reduce(x)


class ChangeChannels(nn.Module):
    """Lightweight channel expansion before refinement."""

    def __init__(self, in_channels: int = 2, out_channels: int = 32) -> None:
        super().__init__()
        self.conv_expand = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)
        self.conv_basicblock = BasicConv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_basicblock(self.conv_expand(x))


class PositionGuidedMaskPatchRefiner(nn.Module):
    """Implements the PG-MPR logic used in MGMap heads.

    The module fuses BEV embeddings with segmentation probabilities and an
    absolute 2D grid prior, mirroring the processing in ``MapHead_Ins``.
    """

    def __init__(self, embed_dims: int = 256, bev_h: int = 30, bev_w: int = 30) -> None:
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.conv_2 = BasicConv2d(embed_dims, 128, kernel_size=3, padding=1)
        self.semantic_output = nn.Conv2d(128, 2, 1)
        self.change_channels = ChangeChannels(2, 32)
        self.process_net = ProcessNet(embed_dims + 32 + 2, embed_dims)

    def gen_grid_2d(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        grid_h = torch.linspace(0, 1, self.bev_h, device=device, dtype=dtype).view(1, 1, self.bev_h, 1)
        grid_w = torch.linspace(0, 1, self.bev_w, device=device, dtype=dtype).view(1, 1, 1, self.bev_w)
        grid = torch.stack((grid_w.expand(1, 1, self.bev_h, self.bev_w), grid_h.expand(1, 1, self.bev_h, self.bev_w)), dim=1)
        grid = grid.reshape(1, 2, self.bev_h, self.bev_w)
        return torch.abs(grid - 0.5)

    def forward(self, bev_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Refine BEV embeddings with segmentation-driven patch cues.

        Returns the segmentation logits and the refined BEV feature map.
        """

        bev_feats = self.conv_2(bev_embed)
        seg_logits = self.semantic_output(bev_feats)
        bev_seg_prob = torch.softmax(seg_logits, dim=1)
        bev_seg_new = self.change_channels(bev_seg_prob)
        grid_2d = self.gen_grid_2d(device=bev_embed.device, dtype=bev_embed.dtype).expand(
            bev_embed.size(0), -1, -1, -1
        )
        bev_feature = torch.cat((bev_embed, bev_seg_new, grid_2d), dim=1)
        bev_feature = self.process_net(bev_feature)
        return seg_logits, bev_feature
