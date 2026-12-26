"""FastPiPo: fast pre/post-processing for deployed vision models."""

from __future__ import annotations

import importlib as _importlib
import typing as _typing

from ._api import greedy_nmm, nmm, nms
from ._anchors import grid_anchors, ssd_default_boxes
from ._classify import classify
from ._decode import masks_from_prototypes, paste_masks, resize_masks, semantic_masks
from ._decode_detect import decode_detr, decode_detr_topk, decode_end2end, decode_rtmo, decode_yolo
from ._decode_torchvision import decode_faster_rcnn, decode_fcos, decode_keypoint_rcnn, decode_retinanet, decode_ssd
from ._fusion import non_maximum_weighted, weighted_boxes_fusion
from ._keypoints import oks_nms, soft_oks_nms
from ._masks import CropMasks
from ._meta import BatchMeta, ImageMeta
from ._top_down import (
    TopDownMeta,
    average_flipped_heatmaps,
    average_flipped_simcc,
    decode_simcc,
    decode_simcc_3d,
    decode_vitpose,
    top_down_crop,
)
from ._pairwise import box_iou, mask_iou
from ._normalize import Normalize, Quantize
from ._preprocess import Preprocessor
from ._resize import Letterbox, NoResize, Resize, ResizeCrop, ResizeShorter
from ._result import (
    ClassifyResult,
    DetectionResult,
    FusionResult,
    Groups,
    MergeResult,
    MultiLabel,
    Pose3DResult,
    PoseResult,
    SoftNmsResult,
)
from ._soft_nms import soft_nms
from ._tiles import merge_tiles
from ._ultra_tiles import merge_tile_maps
from ._tiling import Tiles, crop_tiles, tile_grid
from ._threads import get_num_threads, set_num_threads

__version__ = "0.25.0"

# The adapters for SAHI, supervision and ensemble-boxes are imported on first access (PEP 562), so that
# `import fastpipo` does not pay for them: `fastpipo.sahi`, `from fastpipo import supervision` and
# `import fastpipo.ensemble_boxes` work as before. Type checkers see plain imports.
_ADAPTERS = frozenset({"ensemble_boxes", "sahi", "supervision"})

if _typing.TYPE_CHECKING:
    from . import ensemble_boxes, sahi, supervision
else:

    def __getattr__(name: str) -> object:
        if name in _ADAPTERS:
            module = _importlib.import_module(f".{name}", __name__)
            globals()[name] = module  # later lookups do not reach __getattr__
            return module
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _ADAPTERS)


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
    "Groups",
    "FusionResult",
    "MergeResult",
    "SoftNmsResult",
    "ClassifyResult",
    "DetectionResult",
    "Pose3DResult",
    "PoseResult",
    "CropMasks",
    "MultiLabel",
    "Tiles",
    "TopDownMeta",
    "classify",
    "mask_iou",
    "oks_nms",
    "soft_oks_nms",
    "masks_from_prototypes",
    "paste_masks",
    "resize_masks",
    "semantic_masks",
    "crop_tiles",
    "top_down_crop",
    "decode_detr",
    "decode_detr_topk",
    "decode_end2end",
    "decode_simcc",
    "decode_simcc_3d",
    "decode_vitpose",
    "decode_faster_rcnn",
    "decode_fcos",
    "decode_keypoint_rcnn",
    "decode_retinanet",
    "decode_rtmo",
    "decode_ssd",
    "decode_yolo",
    "tile_grid",
    "average_flipped_heatmaps",
    "average_flipped_simcc",
    "box_iou",
    "greedy_nmm",
    "grid_anchors",
    "nmm",
    "nms",
    "non_maximum_weighted",
    "soft_nms",
    "ssd_default_boxes",
    "weighted_boxes_fusion",
    "merge_tile_maps",
    "merge_tiles",
    "get_num_threads",
    "set_num_threads",
    "ensemble_boxes",
    "sahi",
    "supervision",
    "__version__",
]
