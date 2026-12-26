"""Top-down pose: crop geometry per person box, crops, and the maps back (docs/semantics.md, "v0.15 top-down rules").

The geometry of each rule runs the reference's own NumPy expressions on the same dtypes, one box at a time, so the
bits match on NumPy 1.26 and 2.x (scalar and array promotion rules differ between them and the references use both).
The pixels come from ``cv2.warpAffine``, imported lazily; cv2 is never a hard dependency.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from . import _types
from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._api import _as_numeric
from ._checks import check_bool, check_int, check_option, check_real, check_real_type
from ._resize import _hw
from ._result import Pose3DResult, PoseResult
from ._types import BoxFormat, TopDownRule

_log = logging.getLogger("fastpipo")

_MAX_KERNEL = 1001  # a Gaussian window wider than any heatmap; larger values only cost memory
_RULES = ("rtmlib", "transformers")
_FORMATS = ("xyxy", "xywh")
_CV2_MESSAGE = (
    "This top-down function needs OpenCV (crops, the rtmlib matrices, the rtmlib ViTPose blur). Install one of "
    "'opencv-python' or 'opencv-python-headless' (not both)."
)


def _cv2():
    try:
        import cv2
    except ImportError as e:  # also raised when sys.modules["cv2"] is None
        raise ImportError(_CV2_MESSAGE) from e
    return cv2


# ---- rtmlib rule: pre_processings.bbox_xyxy2cs, top_down_affine and get_warp_matrix -------------------------------


def _rtmlib_geometry(boxes: np.ndarray, in_h: int, in_w: int, padding: float, cv2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centers, scales (after the aspect fix) and matrices of `(N, 4)` xyxy boxes, as rtmlib 0.0.16 computes them one
    box at a time. Its warp matrix comes from three points with rotation 0: the center, the point half a width above it
    and the third corner of their right angle; only `cv2.getAffineTransform` still runs per box."""
    top_left, bottom_right = boxes[:, :2], boxes[:, 2:]
    centers = (top_left + bottom_right) * 0.5
    size = (bottom_right - top_left) * padding
    aspect = in_w / in_h
    width, height = size[:, :1], size[:, 1:]
    scales = np.where(
        width > height * aspect, np.hstack([width, width / aspect]), np.hstack([height * aspect, height])
    )
    src = np.empty((len(boxes), 3, 2), dtype=np.float32)
    above = np.zeros((len(boxes), 2))  # float64, as the reference's product with the rotation matrix
    above[:, 1] = scales[:, 0] * -0.5
    src[:, 0] = centers + 0.0
    src[:, 1] = centers + above
    src[:, 2] = _third_point(src[:, 0], src[:, 1])
    dst = np.empty((1, 3, 2), dtype=np.float32)
    dst[:, 0] = [in_w * 0.5, in_h * 0.5]
    dst[:, 1] = np.array([in_w * 0.5, in_h * 0.5]) + np.array([0.0, in_w * -0.5])
    dst[:, 2] = _third_point(dst[:, 0], dst[:, 1])
    matrices = np.empty((len(boxes), 2, 3), np.float64)
    for i, points in enumerate(src):
        matrices[i] = cv2.getAffineTransform(points, dst[0])
    return centers, scales, matrices


def _third_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The third point of the right angle at each `b` `(N, 2)`, on the side the reference takes."""
    direction = a - b
    return b + np.stack([-direction[:, 1], direction[:, 0]], axis=1)


# ---- transformers rule: VitPoseImageProcessor box_to_center_and_scale, get_warp_matrix --------------------------------


def _transformers_one(row: np.ndarray, in_h: int, in_w: int, padding: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center, scale (`/ 200` units) and float32 matrix of one xywh box, as transformers 5.26 computes them."""
    left, top, width, height = row[:4]
    aspect = in_w / in_h
    center = np.array([left + width * 0.5, top + height * 0.5], dtype=np.float32)
    if width > aspect * height:
        height = width * 1.0 / aspect
    elif width < aspect * height:
        width = height * aspect
    scale = np.array([width / 200.0, height / 200.0], dtype=np.float32)
    scale = scale * padding
    size_input = center * 2.0
    size_dst = np.array((in_w, in_h)) - 1.0
    size_target = scale * 200.0
    theta = np.deg2rad(0)
    matrix = np.zeros((2, 3), dtype=np.float32)
    scale_x = size_dst[0] / size_target[0]
    scale_y = size_dst[1] / size_target[1]
    matrix[0, 0] = math.cos(theta) * scale_x
    matrix[0, 1] = -math.sin(theta) * scale_x
    matrix[0, 2] = scale_x * (
        -0.5 * size_input[0] * math.cos(theta) + 0.5 * size_input[1] * math.sin(theta) + 0.5 * size_target[0]
    )
    matrix[1, 0] = math.sin(theta) * scale_y
    matrix[1, 1] = math.cos(theta) * scale_y
    matrix[1, 2] = scale_y * (
        -0.5 * size_input[0] * math.sin(theta) - 0.5 * size_input[1] * math.cos(theta) + 0.5 * size_target[1]
    )
    return center, scale, matrix


# ---- input handling --------------------------------------------------------------------------------------------------


def _prepare_person_boxes(boxes: Any) -> np.ndarray:
    """`(N, 4)` float32, float64 or int64 boxes (float16 becomes float32; integers stay integers, as in the references)."""
    a = _as_numeric(boxes, "boxes")
    if a.shape == (0,):
        a = a.reshape(0, 4)
    if a.ndim != 2 or a.shape[1] != 4:
        raise ValueError(f"boxes must have shape (N, 4), got {a.shape}")
    if a.dtype.kind == "f" and a.dtype not in (np.float32, np.float64):
        _log.debug("top-down: converting %s boxes to float32", a.dtype)
        a = a.astype(np.float32)
    elif a.dtype.kind in "iu" and a.dtype != np.int64:
        a = a.astype(np.int64)
    if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
        raise ValueError("boxes contain NaN or inf")
    return a


def _padding(padding: Any) -> float:
    value = check_real_type(padding, "padding")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"padding must be a positive finite number, got {padding!r}")
    return value


# ---- TopDownMeta -----------------------------------------------------------------------------------------------------


@dataclass(eq=False)
class TopDownMeta:
    """Crop geometry of N person boxes: what the decoders and the maps back need.

    Attributes:
        centers: ``(N, 2)`` box centers ``(x, y)`` in the original image (the rule's own dtype).
        scales: ``(N, 2)`` box sizes after padding and the aspect fix: pixels for ``rule="rtmlib"``, pixels / 200 for
            ``rule="transformers"`` (the units each reference's decoder reads).
        matrices: ``(N, 2, 3)`` float64 affine matrices from the original image to the crop.
        input_size: ``(h, w)`` of the crop (rtmlib's ``model_input_size`` is ``(w, h)``).
        rule: ``"rtmlib"`` or ``"transformers"``.
    """

    centers: np.ndarray
    scales: np.ndarray
    matrices: np.ndarray
    input_size: tuple[int, int]
    rule: TopDownRule

    def __len__(self) -> int:
        return int(self.matrices.shape[0])

    @classmethod
    def from_boxes(
        cls,
        boxes: npt.ArrayLike,
        *,
        input_size: int | tuple[int, int],
        rule: TopDownRule,
        padding: _types.Real = 1.25,
        box_format: BoxFormat = "xyxy",
    ) -> "TopDownMeta":
        """Geometry of ``boxes`` for a model input of ``input_size`` ``(h, w)`` (an int is square).

        ``rule="rtmlib"`` follows rtmlib 0.0.16 (``bbox_xyxy2cs``, the aspect fix of ``top_down_affine``,
        ``cv2.getAffineTransform``); ``rule="transformers"`` follows ``VitPoseImageProcessor`` 5.26
        (``box_to_center_and_scale``, ``get_warp_matrix``), which reads COCO ``(x, y, w, h)`` boxes:
        ``box_format="xywh"`` passes them as given, ``"xyxy"`` converts first (in the array's dtype, so the last bit
        may differ from a caller's own conversion). Centers and scales are computed in the dtype of the boxes, as NumPy
        does in the references. A box with zero width and height, or with a negative width or height, raises
        ``ValueError``.
        """
        rule = check_option(rule, "rule", _RULES)
        box_format = check_option(box_format, "box_format", _FORMATS)
        in_h, in_w = _hw("input_size", input_size)
        pad = _padding(padding)
        arr = _prepare_person_boxes(boxes)
        if rule == "transformers" and box_format == "xyxy":
            arr = np.concatenate([arr[:, :2], arr[:, 2:] - arr[:, :2]], axis=1)
            extent = arr[:, 2:]
        elif rule == "transformers":
            extent = arr[:, 2:]
        elif box_format == "xywh":
            arr = np.concatenate([arr[:, :2], arr[:, :2] + arr[:, 2:]], axis=1)
            extent = arr[:, 2:] - arr[:, :2]
        else:
            extent = arr[:, 2:] - arr[:, :2]
        if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
            raise ValueError("boxes contain NaN or inf after the conversion to the rule's format")
        bad = np.nonzero((extent < 0).any(axis=1))[0]
        if bad.size:
            raise ValueError(f"box {int(bad[0])} is inverted (negative width or height)")
        bad = np.nonzero((extent == 0).all(axis=1))[0]
        if bad.size:
            raise ValueError(f"box {int(bad[0])} has zero width and height")
        n = arr.shape[0]
        if rule == "rtmlib":
            centers, scales, matrices = _rtmlib_geometry(arr, in_h, in_w, pad, _cv2() if n else None)
        else:
            centers = np.empty((n, 2), np.float32)
            scales = np.empty((n, 2), np.float32)
            matrices = np.empty((n, 2, 3), np.float64)
            for i in range(n):
                c, s, m = _transformers_one(arr[i], in_h, in_w, pad)
                centers[i], scales[i], matrices[i] = c, s, m
        if n:
            det = matrices[:, 0, 0] * matrices[:, 1, 1] - matrices[:, 0, 1] * matrices[:, 1, 0]
            bad = np.nonzero(~np.isfinite(matrices).all(axis=(1, 2)) | ~np.isfinite(det) | (det == 0) | (np.abs(matrices[:, :, :2]).max(axis=(1, 2)) > 1e7))[0]
            if bad.size:
                raise ValueError(f"box {int(bad[0])} is too small: its crop matrix is singular, not finite or magnifies by more than 1e7")
        return cls(centers=centers, scales=scales, matrices=matrices, input_size=(in_h, in_w), rule=rule)

    def points_to_original(self, points: npt.ArrayLike) -> np.ndarray:
        """Map crop-pixel points ``(N, K, D >= 2)`` back to the original image with the inverse of each row's matrix.

        The first two columns move (float64 result); the others (a keypoint score) are copied. For top-down models
        FastPiPo has no decoder for: :func:`decode_simcc` and :func:`decode_vitpose` apply their reference's own map.
        """
        a = _as_numeric(points, "points")
        if a.ndim != 3 or a.shape[2] < 2:
            raise ValueError(f"points must have shape (N, K, D) with D >= 2, got {a.shape}")
        if a.shape[0] != len(self):
            raise ValueError(f"points has {a.shape[0]} rows but the meta has {len(self)} boxes")
        a = a.astype(np.float64)
        if not np.all(np.isfinite(a)):
            raise ValueError("points contain NaN or inf")
        out = a.copy()
        if len(self):
            inv = np.linalg.inv(self.matrices[:, :, :2])
            shifted = a[:, :, :2] - self.matrices[:, None, :, 2]
            out[:, :, :2] = np.einsum("nij,nkj->nki", inv, shifted)
        return out

    def to_dict(self) -> dict:
        """Plain lists and numbers (JSON-ready); :meth:`from_dict` restores the exact arrays."""
        return {
            "centers": self.centers.tolist(),
            "scales": self.scales.tolist(),
            "matrices": self.matrices.tolist(),
            "dtype": str(self.centers.dtype),
            "input_size": list(self.input_size),
            "rule": self.rule,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TopDownMeta":
        rule = check_option(d["rule"], "rule", _RULES)
        dtype = check_option(d["dtype"], "dtype", ("float32", "float64"))
        n = len(d["matrices"])
        in_h, in_w = _hw("input_size", tuple(d["input_size"]))
        return cls(
            centers=np.array(d["centers"], dtype=dtype).reshape(n, 2),
            scales=np.array(d["scales"], dtype=dtype).reshape(n, 2),
            matrices=np.array(d["matrices"], dtype=np.float64).reshape(n, 2, 3),
            input_size=(in_h, in_w),
            rule=rule,
        )


# ---- crops -----------------------------------------------------------------------------------------------------------


def top_down_crop(
    image: npt.ArrayLike,
    boxes: npt.ArrayLike,
    *,
    input_size: int | tuple[int, int],
    rule: TopDownRule,
    padding: _types.Real = 1.25,
    box_format: BoxFormat = "xyxy",
    out: np.ndarray | None = None,
) -> tuple[np.ndarray, TopDownMeta]:
    """One affine crop per box of one image, and the :class:`TopDownMeta` that maps back.

    ``image`` is ``(H, W)`` or ``(H, W, C)`` with C up to 4, kept as given (no channel swap: rtmlib crops BGR images,
    transformers RGB). The result is ``(N, h, w[, C])`` in the image dtype. ``rule="rtmlib"`` takes uint8 or float32
    and is bit-exact with rtmlib 0.0.16 for the same OpenCV build (``cv2.warpAffine``, linear, border 0).
    ``rule="transformers"`` takes uint8 only: the crop is ``cv2.warpAffine`` with transformers' matrix and every pixel
    whose source lies outside ``[0, W - 1] x [0, H - 1]`` set to 0, which reproduces scipy's ``mode="constant"``;
    it differs from the processor's crop by at most 1 level per pixel (docs/semantics.md). ``out`` is an optional
    preallocated result (same shape and dtype, not sharing memory with ``image``). Needs ``opencv-python`` or
    ``opencv-python-headless``.
    """
    meta = TopDownMeta.from_boxes(boxes, input_size=input_size, rule=rule, padding=padding, box_format=box_format)
    img = _as_numeric(image, "image")
    if img.ndim not in (2, 3) or min(img.shape) == 0 or (img.ndim == 3 and img.shape[2] > 4):
        raise ValueError(f"image must have shape (H, W) or (H, W, C) with C <= 4 and no empty axis, got {img.shape}")
    allowed = (np.uint8,) if rule == "transformers" else (np.uint8, np.float32)
    if img.dtype not in allowed:
        names = " or ".join(np.dtype(t).name for t in allowed)
        raise ValueError(f"image must be {names} for rule={rule!r}, got {img.dtype}")
    in_h, in_w = meta.input_size
    n = len(meta)
    shape = (n, in_h, in_w) + img.shape[2:]
    if out is not None:
        if not isinstance(out, np.ndarray):
            raise TypeError(f"out must be a numpy array, got {type(out).__name__}")
        if out.shape != shape or out.dtype != img.dtype:
            raise ValueError(f"out must have shape {shape} and dtype {img.dtype}, got {out.shape} and {out.dtype}")
        if not out.flags.writeable or np.shares_memory(out, img):
            raise ValueError("out must be writeable and must not share memory with image")
    cv2 = _cv2()
    if not img.flags.c_contiguous:
        _log.debug("top_down_crop: copying non-contiguous %s image to a C-contiguous array", img.shape)
        img = np.ascontiguousarray(img)
    result = out if out is not None else np.empty(shape, img.dtype)
    if rule == "transformers" and n:
        height, width = img.shape[:2]
        xs, ys = np.arange(in_w), np.arange(in_h)
    for i in range(n):
        crop = cv2.warpAffine(img, meta.matrices[i], (in_w, in_h), flags=cv2.INTER_LINEAR)
        crop = crop.reshape(shape[1:])
        if rule == "transformers":
            # this rule never rotates: the source x depends on the column alone and the source y on the row
            inv = cv2.invertAffineTransform(meta.matrices[i])
            sx = inv[0, 0] * xs + inv[0, 2]
            sy = inv[1, 1] * ys + inv[1, 2]
            crop[:, (sx < 0) | (sx > width - 1)] = 0
            crop[(sy < 0) | (sy > height - 1)] = 0
        result[i] = crop
    return result, meta


# ---- SimCC ------------------------------------------------------------------------------------------------------------


def _all_finite(arr: np.ndarray) -> bool:
    """No NaN or inf; float32 goes through the C++ scan (no temporary boolean array)."""
    if arr.dtype == np.float32:
        return bool(_core.all_finite(arr))
    return bool(np.all(np.isfinite(arr)))


def _prepare_simcc(a: Any, name: str, check_finite: bool = True) -> np.ndarray:
    """`(N, K, W)` float32 or float64 C-contiguous, finite. An empty list or a `(0,)` array is N = 0.

    ``check_finite=False`` leaves the NaN / inf check to the caller (`decode_simcc` fuses it into the argmax).
    """
    arr = _as_numeric(a, name)
    if arr.shape == (0,):
        arr = arr.reshape(0, 0, 1)
    if arr.ndim != 3:
        raise ValueError(f"{name} must have shape (N, K, W), got {arr.shape}")
    if arr.shape[0] > 0 and (arr.shape[1] == 0 or arr.shape[2] == 0):
        raise ValueError(f"{name} must have K >= 1 and W >= 1, got {arr.shape}")
    if arr.dtype not in (np.float32, np.float64):
        _log.debug("%s: converting dtype %s to float32", name, arr.dtype)
        arr = arr.astype(np.float32)
    if not arr.flags.c_contiguous:
        _log.debug("%s: copying non-contiguous input to a contiguous array", name)
        arr = np.ascontiguousarray(arr)
    if check_finite and not _all_finite(arr):
        raise ValueError(f"{name} contains NaN or inf")
    return arr


def _check_meta(meta: Any, rule: str, n: int | None = None) -> TopDownMeta:
    if not isinstance(meta, TopDownMeta):
        raise TypeError(f"meta must be an fpp.TopDownMeta, got {type(meta).__name__}")
    if meta.rule != rule:
        raise ValueError(f"this decoder needs a meta built with rule={rule!r}, got rule={meta.rule!r}")
    return meta


def _row_argmax(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kernel = _core.row_argmax_f32 if a.dtype == np.float32 else _core.row_argmax_f64
    return kernel(a)


def _row_argmax_finite(a: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    """`_row_argmax` and the NaN / inf check in one read of `a` (``ValueError`` naming the input)."""
    kernel = _core.row_argmax_finite_f32 if a.dtype == np.float32 else _core.row_argmax_finite_f64
    return kernel(a, name)


def _simcc_axes(axes: dict[str, Any], meta: Any, split_ratio: Any) -> tuple[list[np.ndarray], TopDownMeta, float]:
    """The checked SimCC arrays of a decoder (NaN and inf are left to the argmax), its meta and the split ratio."""
    meta = _check_meta(meta, "rtmlib")
    ratio = check_real_type(split_ratio, "split_ratio")
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError(f"split_ratio must be a positive finite number, got {split_ratio!r}")
    arrays = [_prepare_simcc(a, name, False) for name, a in axes.items()]
    first, x = next(iter(axes)), arrays[0]
    for name, a in zip(axes, arrays):
        if a.dtype != x.dtype:
            raise ValueError(f"{first} ({x.dtype}) and {name} ({a.dtype}) must have the same dtype")
        if a.shape[:2] != x.shape[:2]:
            raise ValueError(f"{first} {x.shape} and {name} {a.shape} must agree in N and K")
    if len(x) != len(meta):
        raise ValueError(f"simcc has {len(x)} rows but the meta has {len(meta)} boxes")
    return arrays, meta, ratio


def _input_to_image(points: np.ndarray, meta: TopDownMeta) -> np.ndarray:
    """`(N, K, 2)` pixels of the model input to image coordinates, with rtmlib's operations."""
    in_h, in_w = meta.input_size
    points = points / np.array((in_w, in_h)) * meta.scales[:, None, :]
    return points + meta.centers[:, None, :] - meta.scales[:, None, :] / 2


def decode_simcc(simcc_x: npt.ArrayLike, simcc_y: npt.ArrayLike, meta: TopDownMeta, *, split_ratio: _types.Real = 2.0) -> PoseResult:
    """Decode SimCC outputs (RTMPose, RTMW, DWPose) to image coordinates, as rtmlib 0.0.16 does.

    ``simcc_x`` ``(N, K, Wx)`` and ``simcc_y`` ``(N, K, Wy)`` are float32 or float64 (both the same dtype), one row per
    box of ``meta``, which must come from ``rule="rtmlib"`` (``Wx = split_ratio * in_w``, ``Wy = split_ratio * in_h``
    for the usual models). As ``get_simcc_maximum``: the first maximum per axis, ``score = 0.5 * (max_x + max_y)`` in
    the input dtype, location ``-1`` where the score is ``<= 0``; then ``location / split_ratio / (in_w, in_h) *
    scale + center - scale / 2``. Keypoints are float64, scores keep the input dtype. Bit-exact with
    ``RTMPose.postprocess`` called per box.
    """
    (x, y), meta, ratio = _simcc_axes({"simcc_x": simcc_x, "simcc_y": simcc_y}, meta, split_ratio)
    n, k = x.shape[:2]
    if n == 0:
        return PoseResult(np.empty((0, k, 2), np.float64), np.empty((0, k), x.dtype))
    ix, mx = _row_argmax_finite(x.reshape(n * k, -1), "simcc_x")
    iy, my = _row_argmax_finite(y.reshape(n * k, -1), "simcc_y")
    locs = np.stack((ix, iy), axis=-1).astype(np.float32)
    vals = 0.5 * (mx + my)
    locs[vals <= 0.0] = -1
    return PoseResult(_input_to_image(locs.reshape(n, k, 2) / ratio, meta), vals.reshape(n, k))


def decode_simcc_3d(
    simcc_x: npt.ArrayLike,
    simcc_y: npt.ArrayLike,
    simcc_z: npt.ArrayLike,
    meta: TopDownMeta,
    *,
    split_ratio: _types.Real = 2.0,
    z_range: _types.Real = 2.1744869,
) -> Pose3DResult:
    """Decode 3D SimCC outputs (RTMW3D, RTMPose3d), as rtmlib 0.0.16 does.

    ``simcc_x`` ``(N, K, Wx)``, ``simcc_y`` ``(N, K, Wy)`` and ``simcc_z`` ``(N, K, Wz)`` are float32 or float64 (all the same
    dtype), one row per box of ``meta``, which must come from ``rule="rtmlib"``. As ``get_simcc_maximum3d``: the first
    maximum per axis, ``score = min(max_x, max_y)`` (`decode_simcc` takes their mean; z does not count), location ``-1`` on
    all three axes where the score is ``<= 0``. Depth is ``(location_z / split_ratio / (in_h / 2) - 1) * z_range``.
    Bit-exact with ``RTMPose3d.postprocess`` called per box.
    """
    (x, y, z), meta, ratio = _simcc_axes({"simcc_x": simcc_x, "simcc_y": simcc_y, "simcc_z": simcc_z}, meta, split_ratio)
    depth = check_real_type(z_range, "z_range")
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError(f"z_range must be a positive finite number, got {z_range!r}")
    n, k = x.shape[:2]
    if n == 0:
        flat, solid = np.empty((0, k, 2), np.float64), np.empty((0, k, 3), np.float32)
        return Pose3DResult(flat, np.empty((0, k), x.dtype), solid, solid.copy())
    ix, mx = _row_argmax_finite(x.reshape(n * k, -1), "simcc_x")
    iy, my = _row_argmax_finite(y.reshape(n * k, -1), "simcc_y")
    iz, _ = _row_argmax_finite(z.reshape(n * k, -1), "simcc_z")
    locs = np.stack((ix, iy, iz), axis=-1).astype(np.float32)
    vals = np.minimum(mx, my)
    locs[vals <= 0.0] = -1
    simcc = locs.reshape(n, k, 3) / ratio
    solid = simcc.copy()
    solid[..., 2] = (simcc[..., 2] / (meta.input_size[0] / 2) - 1) * depth
    return Pose3DResult(_input_to_image(simcc[..., :2], meta), vals.reshape(n, k), solid, simcc)


# ---- ViTPose heatmaps --------------------------------------------------------------------------------------------------


def _prepare_heatmaps(a: Any, name: str = "heatmaps", check_finite: bool = True) -> np.ndarray:
    """`(N, K, H, W)` float32 C-contiguous, finite, H and W >= 2. An empty list or a `(0,)` array is N = 0.
    ``check_finite=False`` leaves the NaN / inf check to the caller."""
    arr = _as_numeric(a, name)
    if arr.shape == (0,):
        arr = arr.reshape(0, 0, 2, 2)
    if arr.ndim != 4:
        raise ValueError(f"{name} must have shape (N, K, H, W), got {arr.shape}")
    if arr.shape[0] > 0 and (arr.shape[1] == 0 or arr.shape[2] < 2 or arr.shape[3] < 2):
        raise ValueError(
            f"{name} must have K >= 1 and H, W >= 2 (both references divide by size - 1), got {arr.shape}"
        )
    if arr.dtype != np.float32:
        _log.debug("%s: converting dtype %s to float32", name, arr.dtype)
        arr = arr.astype(np.float32)
    if not arr.flags.c_contiguous:
        _log.debug("%s: copying non-contiguous input to a contiguous array", name)
        arr = np.ascontiguousarray(arr)
    if check_finite and not _all_finite(arr):
        raise ValueError(f"{name} contain NaN or inf")
    return arr


def _gaussian_weights(radius: int) -> np.ndarray:
    """scipy's `_gaussian_kernel1d(sigma=0.8, order=0, radius)` from the centre outward (`weights[j]` at distance j)."""
    sigma2 = 0.8 * 0.8
    x = np.arange(-radius, radius + 1)
    phi = np.exp(-0.5 / sigma2 * x**2)
    phi = phi / phi.sum()
    return np.ascontiguousarray(phi[radius:])


def _blur(maps: np.ndarray, rule: str, kernel: int) -> np.ndarray:
    """`(N, K, H, W)` float32 blurred copy: scipy's Gaussian (transformers) or cv2's (rtmlib)."""
    n, k, h, w = maps.shape
    if rule == "transformers":
        radius = (kernel - 1) // 2
        return _core.gaussian_reflect_f32(maps.reshape(n * k, h, w), _gaussian_weights(radius)).reshape(n, k, h, w)
    cv2 = _cv2()
    out = np.empty_like(maps)
    flat_in, flat_out = maps.reshape(n * k, h, w), out.reshape(n * k, h, w)
    for i in range(n * k):
        dst = flat_out[i]
        r = cv2.GaussianBlur(flat_in[i], (kernel, kernel), 0, dst=dst)  # writes the map in place
        if r is not dst and r.ctypes.data != dst.ctypes.data:  # a build that allocated instead
            dst[...] = r
    return out


def _initial_coords(maps: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """First maximum of each map: `(N, K, 2)` float32 pixel coordinates (-1 where the score is not above the threshold)
    and the `(N, K, 1)` float32 scores, with the references' own expressions."""
    n, k, h, w = maps.shape
    idx, val = _row_argmax(maps.reshape(n * k, h * w))
    scores = val.reshape(n, k, 1)
    coords = np.tile(idx.reshape(n, k, 1), (1, 1, 2)).astype(np.float32)
    coords[:, :, 0] = coords[:, :, 0] % w
    coords[:, :, 1] = coords[:, :, 1] // w
    coords = np.where(np.tile(scores, (1, 1, 2)) > threshold, coords, -1)
    return coords, scores


def _dark_row(blurred: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """DARK refinement of one box (`blurred` `(K, H, W)`, `coords` `(K, 2)`), the code of both references with B = 1.

    `decode_vitpose` calls `_dark_batch`, which equals this per box; this stays as its test reference.

    A keypoint at -1 reads the padded maps at negative flat indices, which wrap inside this box's own maps (D4).
    """
    k, h, w = blurred.shape
    maps = np.log(np.clip(blurred[None], 0.001, 50))
    padded = np.pad(maps, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge").flatten()
    c = coords[None].copy()
    index = c[..., 0] + 1 + (c[..., 1] + 1) * (w + 2)
    index += (w + 2) * (h + 2) * np.arange(0, k).reshape(-1, k)
    index = index.astype(int).reshape(-1, 1)
    i_ = padded[index]
    ix1 = padded[index + 1]
    iy1 = padded[index + w + 2]
    ix1y1 = padded[index + w + 3]
    ix1_y1_ = padded[index - w - 3]
    ix1_ = padded[index - 1]
    iy1_ = padded[index - 2 - w]
    dx = 0.5 * (ix1 - ix1_)
    dy = 0.5 * (iy1 - iy1_)
    derivative = np.concatenate([dx, dy], axis=1).reshape(1, k, 2, 1)
    dxx = ix1 - 2 * i_ + ix1_
    dyy = iy1 - 2 * i_ + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ + ix1_y1_)
    hessian = np.concatenate([dxx, dxy, dxy, dyy], axis=1).reshape(1, k, 2, 2)
    hessian = np.linalg.inv(hessian + np.finfo(np.float32).eps * np.eye(2))
    c -= np.einsum("ijmn,ijnk->ijmk", hessian, derivative).squeeze()
    return c[0]


def _dark_batch(blurred: np.ndarray, coords: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """`_dark_row` for every box at once: `blurred` `(N, K, H, W)`, `coords` `(N, K, 2)` -> `(N, K, 2)`.

    The references take the log of every clipped, edge-padded map and read seven values per joint at flat indices of
    the padded `(K, H + 2, W + 2)` array of one box. This reads the same seven pixels directly: each flat index (with
    the references' wrap of negative indices inside the box, D4) is turned into its padded position and then into the
    pixel the edge padding copies there, and only those values are clipped and passed to `np.log` (one contiguous
    float32 array, the same SIMD loop as the references' contiguous maps). The rest is the references' arithmetic on
    arrays with a box axis, element by element in the same order, so the bits are equal
    (`tests/python/test_top_down_dark.py`).

    With `weights` (`_gaussian_weights`), `blurred` holds the maps before scipy's blur, and only the pixels read here are
    blurred.
    """
    n, k, h, w = blurred.shape
    pw, ph = w + 2, h + 2
    per_box = k * ph * pw
    c = coords.copy()
    index = c[..., 0] + 1 + (c[..., 1] + 1) * (w + 2)
    index += (w + 2) * (h + 2) * np.arange(0, k).reshape(-1, k)
    index = index.astype(int).reshape(n, k, 1)
    offsets = np.array([0, 1, w + 2, w + 3, -w - 3, -1, -2 - w]).reshape(1, 1, 7)
    flat = index + offsets
    flat = np.where(flat < 0, flat + per_box, flat)
    joint, rest = np.divmod(flat, ph * pw)
    py, px = np.divmod(rest, pw)
    y = np.clip(py - 1, 0, h - 1)
    x = np.clip(px - 1, 0, w - 1)
    box = np.arange(n).reshape(n, 1, 1)
    if weights is None:
        picked = np.ascontiguousarray(blurred[box, joint, y, x])
    else:
        at = np.stack([box * k + joint, y, x], axis=-1).reshape(-1, 3).astype(np.int64, copy=False)
        picked = _core.gaussian_reflect_at_f32(blurred.reshape(n * k, h, w), weights, at).reshape(n, k, 7)
    v = np.log(np.clip(picked, 0.001, 50)).reshape(n * k, 7)
    i_, ix1, iy1, ix1y1, ix1_y1_, ix1_, iy1_ = (v[:, j : j + 1] for j in range(7))
    dx = 0.5 * (ix1 - ix1_)
    dy = 0.5 * (iy1 - iy1_)
    derivative = np.concatenate([dx, dy], axis=1).reshape(n, k, 2, 1)
    dxx = ix1 - 2 * i_ + ix1_
    dyy = iy1 - 2 * i_ + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ + ix1_y1_)
    hessian = np.concatenate([dxx, dxy, dxy, dyy], axis=1).reshape(n, k, 2, 2)
    hessian = np.linalg.inv(hessian + np.finfo(np.float32).eps * np.eye(2))
    c -= np.einsum("ijmn,ijnk->ijmk", hessian, derivative).reshape(n, k, 2)
    return c


def _transformers_map(coords: np.ndarray, center: np.ndarray, scale: np.ndarray, h: int, w: int) -> np.ndarray:
    """`transform_preds` of VitPoseImageProcessor for one box (`scale` in units of 200 pixels)."""
    scale = scale * 200.0
    scale_y = scale[1] / (h - 1.0)
    scale_x = scale[0] / (w - 1.0)
    target = np.ones_like(coords)
    target[:, 0] = coords[:, 0] * scale_x + center[0] - scale[0] * 0.5
    target[:, 1] = coords[:, 1] * scale_y + center[1] - scale[1] * 0.5
    return target


def decode_vitpose(
    heatmaps: npt.ArrayLike, meta: TopDownMeta, *, kernel: int = 11, score_threshold: _types.Real = 0.0
) -> PoseResult:
    """Decode ViTPose heatmaps ``(N, K, H, W)`` to image coordinates (argmax, DARK refinement, map back).

    The rule comes from ``meta.rule``. ``"transformers"`` equals ``VitPoseImageProcessor.keypoints_from_heatmaps``
    (scipy's ``gaussian_filter(sigma=0.8, radius=(kernel - 1) // 2)``; float32 keypoints); ``"rtmlib"`` equals
    rtmlib's ``ViTPose.postprocess`` (``cv2.GaussianBlur((kernel, kernel), 0)``, sigma 2.0 for kernel 11, then the
    UDP map back with ``size - 1``; float64 keypoints; needs OpenCV). A joint whose maximum is not above 0 (above
    ``score_threshold`` for rtmlib) is at location -1 before the refinement and keeps its score; callers filter on the
    score. Each box is refined on its own: transformers called with several boxes lets such a joint read the maps of the
    previous box, which this function never does (it equals the references called per box). ``score_threshold`` applies
    to the rtmlib rule only (transformers' ``threshold`` returns ragged lists: mask ``scores > t`` instead). The
    input array is not modified.
    """
    if not isinstance(meta, TopDownMeta):
        raise TypeError(f"meta must be an fpp.TopDownMeta, got {type(meta).__name__}")
    kernel = check_int(kernel, "kernel", minimum=1)
    if kernel % 2 == 0 or kernel > _MAX_KERNEL:
        raise ValueError(f"kernel must be odd and at most {_MAX_KERNEL}, got {kernel}")
    threshold = check_real(score_threshold, "score_threshold")
    if not math.isfinite(threshold):
        raise ValueError(f"score_threshold must be finite, got {score_threshold!r}")
    if meta.rule == "transformers" and threshold != 0.0:
        raise ValueError("score_threshold applies to the rtmlib rule only (mask scores > t instead)")
    maps = _prepare_heatmaps(heatmaps)
    n, k, h, w = maps.shape
    if n != len(meta):
        raise ValueError(f"heatmaps has {n} rows but the meta has {len(meta)} boxes")
    if n == 0:
        return PoseResult(np.empty((0, k, 2), np.float32 if meta.rule == "transformers" else np.float64), np.empty((0, k), np.float32))
    coords, scores = _initial_coords(maps, 0.0 if meta.rule == "transformers" else threshold)
    if meta.rule == "transformers":
        refined = _dark_batch(maps, coords, _gaussian_weights((kernel - 1) // 2))
        keypoints = np.stack(
            [_transformers_map(refined[i], meta.centers[i], meta.scales[i], h, w) for i in range(n)]
        )
    else:
        refined = _dark_batch(_blur(maps, meta.rule, kernel), coords)
        scale, center = meta.scales[:, None, :], meta.centers[:, None, :]
        keypoints = refined / (np.array([w, h]) - 1) * scale
        keypoints = keypoints + center - scale / 2
    return PoseResult(keypoints, np.squeeze(scores, axis=2))


# ---- flip testing ------------------------------------------------------------------------------------------------------


def _flip_table(flip_indices: Any, k: int) -> np.ndarray:
    """The checked ``flip_indices``: every keypoint's mirrored partner, itself for one on the middle line."""
    table = np.asarray(flip_indices)
    if table.dtype.kind not in "iu":
        raise TypeError(f"flip_indices must be integers, got dtype {table.dtype}")
    if table.shape != (k,):
        raise ValueError(f"flip_indices must have one index per keypoint ({k}), got shape {table.shape}")
    if table.min() < 0 or table.max() >= k:
        raise ValueError(f"flip_indices must be between 0 and {k - 1}")
    if not np.array_equal(table[table], np.arange(k)):
        raise ValueError("flip_indices must list pairs: when keypoint a mirrors to b, b must mirror to a")
    return np.ascontiguousarray(table, np.int64)


def _flip_average(
    maps: np.ndarray, flipped: np.ndarray, table: np.ndarray, names: tuple[str, str], mirror: bool = True, shift: bool = False
) -> np.ndarray:
    """The float mean of ``maps`` and the joints ``table`` of ``flipped``, whose last axis is reversed with ``mirror`` and then
    moved one column to the right with ``shift``. The NaN / inf check of both is part of the same pass."""
    out = np.empty_like(maps)
    kernel = _core.flip_average_f32 if maps.dtype == np.float32 else _core.flip_average_f64
    four = (*maps.shape[:2], -1, maps.shape[-1])
    if not kernel(maps.reshape(four), flipped.reshape(four), table, mirror, shift, out.reshape(four)):
        raise ValueError(f"{names[1] if _all_finite(maps) else names[0]} contains NaN or inf")
    return out


def average_flipped_heatmaps(
    heatmaps: npt.ArrayLike, flipped: npt.ArrayLike, flip_indices: npt.ArrayLike, *, shift: bool = False
) -> np.ndarray:
    """Average the heatmaps of an image and of its mirror image (flip testing), before `decode_vitpose`.

    ``heatmaps`` and ``flipped`` are ``(N, K, H, W)``: the outputs of the model for the crops and for ``crops[:, :, ::-1]``.
    ``flip_indices[k]`` is the keypoint that keypoint ``k`` becomes in a mirror (left eye and right eye), as in the metadata of
    mmpose's datasets. The second maps are mirrored back, their keypoints exchanged, and the mean is taken in float32.
    ``shift=True`` moves the mirrored maps one column to the right first (mmpose's ``shift_heatmap``, for models without UDP).
    Bit-exact with the flip test of mmpose 1.3.2 and with transformers' ``flip_back`` followed by the mean. Do not
    pass ``flip_pairs`` to transformers' ViTPose as well: it would mirror the maps back twice.
    """
    shift = check_bool(shift, "shift")
    maps, mirrored = _prepare_heatmaps(heatmaps, check_finite=False), _prepare_heatmaps(flipped, "flipped", False)
    if maps.shape != mirrored.shape:
        raise ValueError(f"heatmaps {maps.shape} and flipped {mirrored.shape} must have the same shape")
    if len(maps) == 0:
        return maps.copy()
    return _flip_average(maps, mirrored, _flip_table(flip_indices, maps.shape[1]), ("heatmaps", "flipped"), shift=shift)


def average_flipped_simcc(
    simcc_x: npt.ArrayLike, simcc_y: npt.ArrayLike, flipped_x: npt.ArrayLike, flipped_y: npt.ArrayLike, flip_indices: npt.ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Average the SimCC outputs of an image and of its mirror image (flip testing), before `decode_simcc`.

    ``simcc_x`` and ``flipped_x`` are ``(N, K, Wx)``, ``simcc_y`` and ``flipped_y`` ``(N, K, Wy)``, all float32 or all float64.
    ``flip_indices`` is that of `average_flipped_heatmaps`. The keypoints of the mirrored output are exchanged and its x axis
    is reversed. Returns ``(x, y)`` in the input dtype. Bit-exact with the flip test of mmpose 1.3.2 (``RTMCCHead``).
    """
    arrays = {"simcc_x": simcc_x, "flipped_x": flipped_x, "simcc_y": simcc_y, "flipped_y": flipped_y}
    x, back_x, y, back_y = (_prepare_simcc(a, name, False) for name, a in arrays.items())
    if len({a.dtype for a in (x, back_x, y, back_y)}) > 1:
        raise ValueError("simcc_x, simcc_y, flipped_x and flipped_y must have the same dtype")
    for name, a, b in (("x", x, back_x), ("y", y, back_y)):
        if a.shape != b.shape:
            raise ValueError(f"simcc_{name} {a.shape} and flipped_{name} {b.shape} must have the same shape")
    if x.shape[:2] != y.shape[:2]:
        raise ValueError(f"simcc_x {x.shape} and simcc_y {y.shape} must agree in N and K")
    if len(x) == 0:
        return x.copy(), y.copy()
    table = _flip_table(flip_indices, x.shape[1])
    return (
        _flip_average(x, back_x, table, ("simcc_x", "flipped_x")),
        _flip_average(y, back_y, table, ("simcc_y", "flipped_y"), mirror=False),
    )
