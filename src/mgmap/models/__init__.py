from .backbones import SimpleBackbone
from .head import MapHead
from .mgmap import MGMap
from .losses import PtsL1Loss, SimpleLoss, DiceLoss
from .assigner import NaiveAssigner
from .transformer import IdentityTransformer

__all__ = [
    "SimpleBackbone",
    "MapHead",
    "MGMap",
    "PtsL1Loss",
    "SimpleLoss",
    "DiceLoss",
    "NaiveAssigner",
    "IdentityTransformer",
]
