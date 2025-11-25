"""Standalone MGMap-lite package."""
from mgmap.registry import (
    DATASETS,
    MODELS,
    BACKBONES,
    HEADS,
    LOSSES,
    ASSIGNERS,
    TRANSFORMERS,
    build_from_cfg,
)
from mgmap import datasets, models

__all__ = [
    "DATASETS",
    "MODELS",
    "BACKBONES",
    "HEADS",
    "LOSSES",
    "ASSIGNERS",
    "TRANSFORMERS",
    "build_from_cfg",
    "datasets",
    "models",
]
