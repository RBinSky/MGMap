"""Mask-activated instance decoder extracted from the MGMap plugin.

This is a lightweight copy of the original MapDecoder implementation that
wraps a list of transformer layers and augments queries with instance-aware
features derived from BEV segmentation masks.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
from torch import nn


class MapDecoder(nn.Module):
    """MAI decoder that activates queries using instance masks.

    The module mirrors the behavior of the upstream MGMap MapDecoder while
    reducing dependencies on MMCV/MMDetection. Callers should provide a list of
    transformer ``layers`` whose signature matches ``layer(output, *args,
    reference_points=..., key_padding_mask=..., **kwargs)``.
    """

    def __init__(
        self,
        layers: Sequence[nn.Module],
        embed_dims: int = 256,
        return_intermediate: bool = False,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.return_intermediate = return_intermediate

        self.linear1 = nn.Linear(embed_dims, embed_dims)
        self.ins_conv = nn.Sequential(
            nn.Conv2d(embed_dims, embed_dims // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dims // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims // 2, 50, kernel_size=1, padding=0),
        )

    def forward(
        self,
        query: torch.Tensor,
        *args: torch.Tensor,
        reference_points: Optional[torch.Tensor] = None,
        lidar_feat: Optional[torch.Tensor] = None,
        reg_branches: Optional[Sequence[nn.Module]] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        output = query
        intermediate: List[torch.Tensor] = []
        intermediate_reference_points: List[torch.Tensor] = []
        intermediate_ins: List[torch.Tensor] = []

        if lidar_feat is None:
            raise ValueError("lidar_feat is required for mask activation")

        bs, feat_dim, tmp_h, tmp_w = lidar_feat.shape
        iam = self.ins_conv(lidar_feat)
        iam_prob = iam.sigmoid().view(bs, 50, -1)
        normalizer = iam_prob.sum(-1).clamp(min=1e-6)
        iam_prob_norm_hw = iam_prob / normalizer[:, :, None]
        all_inst_features = torch.bmm(
            iam_prob_norm_hw, lidar_feat.view(bs, feat_dim, -1).permute(0, 2, 1)
        )

        output = output + self.linear1(all_inst_features).unsqueeze(2).repeat(1, 1, 20, 1).flatten(1, 2).permute(1, 0, 2)

        for lid, layer in enumerate(self.layers):
            reference_points_input = reference_points[..., :2].unsqueeze(2)
            output = layer(
                output,
                *args,
                reference_points=reference_points_input,
                key_padding_mask=key_padding_mask,
                **kwargs,
            )
            output = output.permute(1, 0, 2)

            if reg_branches is not None:
                tmp = reg_branches[lid](output)
                new_reference_points = torch.zeros_like(reference_points)
                new_reference_points[..., :2] = tmp[..., :2] + inverse_sigmoid(reference_points[..., :2])
                new_reference_points = new_reference_points.sigmoid()
                reference_points = new_reference_points.detach()

            output = output.permute(1, 0, 2)
            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)
                intermediate_ins.append(iam)

        if self.return_intermediate:
            return (
                torch.stack(intermediate),
                torch.stack(intermediate_reference_points),
                torch.stack(intermediate_ins),
            )

        return output, reference_points, intermediate_ins


class PositionEmbeddingSine(nn.Module):
    """Sine/cosine positional embedding used by the decoder."""

    def __init__(
        self, num_pos_feats: int = 64, temperature: float = 10000, normalize: bool = False, scale: Optional[float] = None
    ) -> None:
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        self.scale = 2 * math.pi if scale is None else scale

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = torch.zeros((x.size(0), x.size(2), x.size(3)), device=x.device, dtype=torch.bool)
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Numerically stable inverse sigmoid."""
    x = x.clamp(min=0, max=1)
    return torch.log(x / (1 - x + eps) + eps)
