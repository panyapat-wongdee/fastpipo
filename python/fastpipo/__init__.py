"""FastPiPo: fast pre/post-processing for deployed vision models."""

from . import sahi, supervision
from ._api import greedy_nmm, nmm, nms, nms_result
from ._result import GreedyNmmResult, Groups, MergeResult
from ._tiles import merge_tiles
from ._tiling import Tiles, crop_tiles, tile_grid

__version__ = "0.1.0"

__all__ = [
    "GreedyNmmResult",
    "Groups",
    "MergeResult",
    "Tiles",
    "crop_tiles",
    "tile_grid",
    "greedy_nmm",
    "nmm",
    "nms",
    "nms_result",
    "merge_tiles",
    "sahi",
    "supervision",
    "__version__",
]
