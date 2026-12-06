"""FastPiPo: fast pre/post-processing for deployed vision models."""

from . import ensemble_boxes, sahi, supervision
from ._api import greedy_nmm, nmm, nms, nms_result
from ._classify import classify
from ._decode import masks_from_prototypes, paste_masks, resize_masks, semantic_masks
from ._fusion import non_maximum_weighted, weighted_boxes_fusion
from ._masks import CropMasks
from ._meta import BatchMeta, ImageMeta
from ._normalize import Normalize, Quantize
from ._preprocess import Preprocessor
from ._resize import Letterbox, NoResize, Resize, ResizeCrop, ResizeShorter
from ._result import (
    ClassifyResult,
    FusionResult,
    GreedyNmmResult,
    Groups,
    MergeResult,
    MultiLabel,
    SoftNmsResult,
)
from ._soft_nms import soft_nms
from ._tiles import merge_tiles
from ._tiling import Tiles, crop_tiles, tile_grid

__version__ = "0.7.0"

__all__ = [
    "BatchMeta",
    "ImageMeta",
    "Letterbox",
    "NoResize",
    "Normalize",
    "Preprocessor",
    "Quantize",
    "Resize",
    "ResizeCrop",
    "ResizeShorter",
    "GreedyNmmResult",
    "Groups",
    "FusionResult",
    "MergeResult",
    "SoftNmsResult",
    "ClassifyResult",
    "CropMasks",
    "MultiLabel",
    "Tiles",
    "classify",
    "masks_from_prototypes",
    "paste_masks",
    "resize_masks",
    "semantic_masks",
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
