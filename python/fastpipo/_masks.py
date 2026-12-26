"""Mask containers: `CropMasks` (per-instance crops in CSR form) and input validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time

_log = logging.getLogger("fastpipo")


def _check_dtype(name: str, a: object, dtype) -> np.ndarray:
    if not isinstance(a, np.ndarray) or a.dtype != np.dtype(dtype):
        got = a.dtype if isinstance(a, np.ndarray) else type(a).__name__
        raise ValueError(f"CropMasks.{name} must be a {np.dtype(dtype).name} array, got {got}")
    return a


@dataclass(frozen=True, eq=False)
class CropMasks:
    """N boolean masks stored as crops of an `image_shape` image.

    Crop `i` covers rows `[y, y + h)` and columns `[x, x + w)` where `(x, y) = offsets[i]` and
    `(h, w) = shapes[i]`; its pixels are `data[indptr[i]:indptr[i + 1]]`, row-major. An empty mask
    has a crop of size 0.
    """

    data: np.ndarray  # (M,) bool
    indptr: np.ndarray  # (N + 1,) int64
    offsets: np.ndarray  # (N, 2) int32, (x, y)
    shapes: np.ndarray  # (N, 2) int32, (h, w)
    image_shape: tuple[int, int]  # (H, W)

    def __post_init__(self) -> None:
        _check_dtype("data", self.data, np.bool_)
        _check_dtype("indptr", self.indptr, np.int64)
        _check_dtype("offsets", self.offsets, np.int32)
        _check_dtype("shapes", self.shapes, np.int32)
        if self.data.ndim != 1 or self.indptr.ndim != 1:
            raise ValueError("CropMasks.data and indptr must be 1-D")
        n = self.indptr.shape[0] - 1
        if n < 0:
            raise ValueError("CropMasks.indptr must have N + 1 entries")
        if self.offsets.shape != (n, 2) or self.shapes.shape != (n, 2):
            raise ValueError("CropMasks.offsets and shapes must have shape (N, 2)")
        try:
            h_img, w_img = (int(v) for v in self.image_shape)
        except (TypeError, ValueError):
            raise ValueError("image_shape must be (height, width)") from None
        if len(self.image_shape) != 2 or h_img < 0 or w_img < 0:
            raise ValueError("image_shape must be two non-negative integers")
        if (self.shapes < 0).any():
            raise ValueError("CropMasks.shapes must be non-negative")
        if (self.offsets < 0).any():
            raise ValueError("CropMasks.offsets must be non-negative")
        x, y = self.offsets[:, 0].astype(np.int64), self.offsets[:, 1].astype(np.int64)
        h, w = self.shapes[:, 0].astype(np.int64), self.shapes[:, 1].astype(np.int64)
        if ((x + w) > w_img).any() or ((y + h) > h_img).any():
            raise ValueError("a crop extends outside image_shape")
        if self.indptr[0] != 0 or (np.diff(self.indptr) != h * w).any():
            raise ValueError("indptr must start at 0 and its steps must equal h * w of each crop")
        if self.data.shape[0] != self.indptr[-1]:
            raise ValueError("data length must equal indptr[-1]")
        object.__setattr__(self, "image_shape", (h_img, w_img))

    def __len__(self) -> int:
        return self.indptr.shape[0] - 1

    @classmethod
    def from_dense(cls, masks: npt.ArrayLike) -> "CropMasks":
        m = np.asarray(masks)
        if m.dtype != np.bool_ or m.ndim != 3:
            raise ValueError("from_dense needs a bool array of shape (N, H, W); use .astype(bool)")
        if not m.flags.c_contiguous:
            _log.debug("masks: copying non-contiguous input to a contiguous array")
            m = np.ascontiguousarray(m)
        data, indptr, offsets, shapes = _core.dense_to_crops(m)
        return cls(data.view(np.bool_), indptr, offsets, shapes, (m.shape[1], m.shape[2]))

    def to_dense(self) -> np.ndarray:
        return self._dense_rows(None)

    def _dense_rows(self, rows: np.ndarray | None) -> np.ndarray:
        """``select(rows).to_dense()`` without the crops in between (every mask for None)."""
        h, w = self.image_shape
        return _core.crops_to_dense(
            self.data.view(np.uint8), self.indptr, self.offsets, self.shapes, h, w, rows
        ).view(np.bool_)

    def crop(self, i: int) -> np.ndarray:
        """The `(h, w)` bool crop of mask `i` (a view)."""
        h, w = (int(v) for v in self.shapes[i])
        return self.data[self.indptr[i] : self.indptr[i + 1]].reshape(h, w)

    def select(self, indices: npt.ArrayLike) -> "CropMasks":
        idx = np.asarray(indices)
        if idx.dtype == np.bool_:
            idx = np.flatnonzero(idx)
        idx = idx.astype(np.int64, copy=False).reshape(-1)
        n = len(self)
        if idx.size and (idx.min() < -n or idx.max() >= n):
            raise IndexError(f"index out of range for {n} masks")
        idx = np.where(idx < 0, idx + n, idx)
        lens = (self.indptr[idx + 1] - self.indptr[idx]).astype(np.int64)
        indptr = np.zeros(idx.shape[0] + 1, np.int64)
        np.cumsum(lens, out=indptr[1:])
        parts = [self.data[self.indptr[i] : self.indptr[i + 1]] for i in idx]
        data = np.concatenate(parts) if parts else np.zeros(0, np.bool_)
        return CropMasks(
            np.ascontiguousarray(data),
            indptr,
            np.ascontiguousarray(self.offsets[idx]),
            np.ascontiguousarray(self.shapes[idx]),
            self.image_shape,
        )

    def area(self) -> np.ndarray:
        """Number of True pixels of each mask, `(N,)` int64."""
        n = len(self)
        if n == 0 or self.data.size == 0:
            return np.zeros(n, np.int64)
        c = np.concatenate(([0], np.cumsum(self.data, dtype=np.int64)))
        return c[self.indptr[1:]] - c[self.indptr[:-1]]

    def tight_boxes(self) -> np.ndarray:
        """Crop rectangles as `(N, 4)` float64 `x, y, x + w, y + h` (exclusive maximum)."""
        x = self.offsets[:, 0].astype(np.float64)
        y = self.offsets[:, 1].astype(np.float64)
        return np.stack([x, y, x + self.shapes[:, 1], y + self.shapes[:, 0]], axis=1)


def _as_crops(masks, n: int, name: str = "masks") -> tuple[CropMasks, bool]:
    """Validate mask input for `n` detections; returns `(crops, was_dense)`."""
    if isinstance(masks, CropMasks):
        if len(masks) != n:
            raise ValueError(f"{name} has {len(masks)} masks for {n} boxes")
        return masks, False
    m = np.asarray(masks)
    if m.dtype != np.bool_:
        raise ValueError(
            f"{name} must be a bool array (or CropMasks), got {m.dtype}; "
            "convert with .astype(bool) after thresholding"
        )
    if m.ndim != 3:
        raise ValueError(f"{name} must have shape (N, H, W), got {m.shape}")
    if m.shape[0] != n:
        raise ValueError(f"{name} has {m.shape[0]} masks for {n} boxes")
    return CropMasks.from_dense(m), True


def _like_input(crops: CropMasks, was_dense: bool):
    """Return `crops` in the form the caller passed in."""
    return crops.to_dense() if was_dense else crops
