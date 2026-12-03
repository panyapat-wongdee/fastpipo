"""FastPiPo: fast pre/post-processing for deployed vision models."""

from . import sahi, supervision
from ._api import greedy_nmm, nmm, nms, nms_result
from ._result import GreedyNmmResult, Groups, MergeResult, SoftNmsResult
from ._soft_nms import soft_nms
from ._tiles import merge_tiles
from ._tiling import Tiles, crop_tiles, tile_grid

__version__ = "0.3.0"

__all__ = [
    "GreedyNmmResult",
    "Groups",
    "MergeResult",
    "SoftNmsResult",
    "Tiles",
    "crop_tiles",
    "tile_grid",
    "greedy_nmm",
    "nmm",
    "nms",
    "nms_result",
    "soft_nms",
    "merge_tiles",
    "sahi",
    "supervision",
    "__version__",
]
