"""Lightweight transformer-style blocks to mimic MGMap interfaces."""
from __future__ import annotations

import torch
from torch import nn

from mgmap.registry import TRANSFORMERS


@TRANSFORMERS.register_module()
class IdentityTransformer(nn.Module):
    """Pass-through module keeping the API compatible."""

    def __init__(self, embed_dims: int = 128):
        super().__init__()
        self.proj = nn.Linear(embed_dims, embed_dims)

    def forward(self, query: torch.Tensor, context: torch.Tensor | None = None):
        return self.proj(query)
