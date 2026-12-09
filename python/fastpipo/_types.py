"""Type aliases shared by the public signatures."""

from __future__ import annotations

from typing import Literal

Metric = Literal["iou", "ios"]
TileMetric = Literal["iou", "ios", "oks"]
Semantics = Literal["sahi", "supervision"]
TileSemantics = Literal["sahi", "supervision", "ultralytics"]
NmsSemantics = Literal["sahi", "supervision", "torchvision"]
SoftSemantics = Literal["supervision", "supervision_0_32", "ensemble_boxes"]
FusionSemantics = Literal["supervision", "ensemble_boxes"]
TileMethod = Literal["greedy_nmm", "nmm", "nms", "soft_nms", "wbf"]
Decay = Literal["gaussian", "linear"]
Order = Literal["hw", "wh"]
MapMode = Literal["blend", "center"]
Activation = Literal["softmax", "sigmoid", "none"]
Chain = Literal["two_step", "direct"]
MaskOutput = Literal["dense", "crop"]
ResizeMode = Literal["bilinear", "nearest", "nearest_cv2"]
Clustering = Literal["sequential", "seed"]
TopDownRule = Literal["rtmlib", "transformers"]
BoxFormat = Literal["xyxy", "xywh"]
