"""FastPiPo: fast pre/post-processing for deployed vision models."""

from . import ensemble_boxes, sahi, supervision
from ._api import greedy_nmm, nmm, nms, nms_result
from ._fusion import non_maximum_weighted, weighted_boxes_fusion
from ._result import FusionResult, GreedyNmmResult, Groups, MergeResult, SoftNmsResult
from ._soft_nms import soft_nms
from ._tiles import merge_tiles
from ._tiling import Tiles, crop_tiles, tile_grid

__version__ = "0.4.0"

__all__ = [
    "GreedyNmmResult",
    "Groups",
    "FusionResult",
    "MergeResult",
    "SoftNmsResult",
    "Tiles",
    "crop_tiles",
    "tile_grid",
    "greedy_nmm",
    "nmm",
    "nms",
    "nms_result",
    "non_maximum_weighted",
    "soft_nms",
    "weighted_boxes_fusion",
    "merge_tiles",
    "ensemble_boxes",
    "sahi",
    "supervision",
    "__version__",
]
