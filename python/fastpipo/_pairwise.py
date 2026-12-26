"""Pairwise overlap matrices that follow supervision (0.33 for the mask union, 0.32.3 and 0.33 for boxes): `box_iou` for HBB and OBB, `mask_iou` for masks."""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt

from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from . import _types
from ._checks import check_option
from ._masks import CropMasks

_log = logging.getLogger("fastpipo")
_METRICS = {"iou": 0, "ios": 1}
_EXACT_INT = 2**53  # float64 holds integers up to here exactly


def _metric_code(metric: str) -> int:
    return _METRICS[check_option(metric, "metric", tuple(_METRICS), lower=True)]


def _boxes(x, name: str) -> np.ndarray:
    """A numeric array: integers, unsigned integers and floats; bool, complex, string and object raise."""
    a = np.asarray(x)
    if a.dtype.kind not in "iuf":
        raise TypeError(f"{name} must hold real numbers (integer or float), got dtype {a.dtype}")
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise ValueError(f"{name} contain NaN or inf")
    return a


def _beyond_float64_integers(a: np.ndarray) -> bool:
    """True for a 64-bit integer array with a value float64 cannot hold exactly."""
    if a.dtype.kind not in "iu" or a.dtype.itemsize < 8 or not a.size:
        return False
    return int(a.min()) < -_EXACT_INT or int(a.max()) > _EXACT_INT


def _check_exact_integers(pa: np.ndarray, pb: np.ndarray, kind: str) -> None:
    """supervision takes an exact integer path that FastPiPo does not reproduce: HBB when both inputs are
    integer arrays, OBB for each integer array; otherwise it casts to float64 as FastPiPo does."""
    both_int = pa.dtype.kind in "iu" and pb.dtype.kind in "iu"
    for name, a in (("a", pa), ("b", pb)):
        if _beyond_float64_integers(a) and (kind == "obb" or both_int):
            raise ValueError(
                f"{name} has integer coordinates beyond 2**53, which float64 cannot hold exactly; "
                "supervision has a special exact path there that FastPiPo does not reproduce"
            )


def _kind_of(a: np.ndarray, name: str) -> str:
    """`"hbb"` for `(N, 4)`, `"obb"` for `(N, 4, 2)`."""
    if a.ndim == 2 and a.shape[1] == 4:
        return "hbb"
    if a.ndim == 3 and a.shape[1:] == (4, 2):
        return "obb"
    hint = "; use corners.reshape(-1, 4, 2) for flat oriented boxes" if a.ndim == 2 and a.shape[1] == 8 else ""
    raise ValueError(f"{name} must have shape (N, 4) or (N, 4, 2), got {a.shape}{hint}")


def _contiguous(a: np.ndarray, dtype, name: str) -> np.ndarray:
    if a.dtype != dtype:
        _log.debug("%s: converting dtype %s to %s", name, a.dtype, np.dtype(dtype))
    elif not a.flags.c_contiguous:
        _log.debug("%s: copying non-contiguous input to a contiguous array", name)
    return np.ascontiguousarray(a, dtype=dtype)


def _check_out(out, shape: tuple[int, int], dtype, inputs: tuple) -> np.ndarray:
    if not isinstance(out, np.ndarray):
        raise TypeError(f"out must be a numpy array, got {type(out).__name__}")
    if out.shape != shape:
        raise ValueError(f"out must have shape {shape}, got {out.shape}")
    if out.dtype != dtype:
        raise ValueError(f"out must have dtype {np.dtype(dtype)}, got {out.dtype}")
    if not out.flags.c_contiguous or not out.flags.writeable:
        raise ValueError("out must be a C-contiguous, writable array")
    for x in inputs:
        arrays = (x.data, x.indptr, x.offsets, x.shapes) if isinstance(x, CropMasks) else (x,)
        if any(isinstance(arr, np.ndarray) and np.may_share_memory(out, arr) for arr in arrays):
            raise ValueError("out must not share memory with the inputs")
    return out


def _mask_crops(m, name: str) -> CropMasks:
    """`CropMasks` as is; a dense bool `(N, H, W)` array is converted (uint8 and other dtypes raise)."""
    if isinstance(m, CropMasks):
        return m
    a = np.asarray(m)
    if a.dtype != np.bool_:
        raise ValueError(
            f"{name} must be a bool array (or CropMasks), got {a.dtype}; convert with .astype(bool) after thresholding"
        )
    if a.ndim != 3:
        raise ValueError(f"{name} must have shape (N, H, W), got {a.shape}")
    return CropMasks.from_dense(a)


def mask_iou(a: npt.ArrayLike | CropMasks, b: npt.ArrayLike | CropMasks, *, metric: _types.Metric = "iou", out: np.ndarray | None = None) -> np.ndarray:
    """Pairwise IoU or IoS of two sets of masks of one image, as the full `(N, M)` float64 matrix.

    `a` and `b` are dense bool `(N, H, W)` arrays or `fpp.CropMasks`, in any combination, with the same
    image shape. The pixels are counted as supervision 0.33 does (`mask_iou_batch`, exact union, dense and
    `CompactMask`): in float32 while `H * W <= 2**24`, in float64 above, and a pair with a zero
    denominator is 0. Masks are compared through their crops, so the cost follows the mask areas, not
    `N * M * H * W`. `out`, when given, is filled and returned: shape `(N, M)`, float64, C-contiguous, not
    overlapping the inputs.
    """
    code = _metric_code(metric)
    ca = _mask_crops(a, "a")
    cb = ca if b is a else _mask_crops(b, "b")
    if tuple(ca.image_shape) != tuple(cb.image_shape):
        raise ValueError(f"a and b must have the same image shape, got {tuple(ca.image_shape)} and {tuple(cb.image_shape)}")
    n, m = len(ca), len(cb)
    if out is not None:
        _check_out(out, (n, m), np.float64, (a, b))
    else:
        out = np.empty((n, m), np.float64)
    if n == 0 or m == 0:
        return out
    h, w = ca.image_shape
    _core.mask_iou(
        np.ascontiguousarray(ca.data.view(np.uint8)), ca.indptr, np.ascontiguousarray(ca.offsets), np.ascontiguousarray(ca.shapes),
        np.ascontiguousarray(cb.data.view(np.uint8)), cb.indptr, np.ascontiguousarray(cb.offsets), np.ascontiguousarray(cb.shapes),
        int(h), int(w), code, out,
    )
    return out


def box_iou(a: npt.ArrayLike, b: npt.ArrayLike, *, metric: _types.Metric = "iou", out: np.ndarray | None = None) -> np.ndarray:
    """Pairwise IoU or IoS of two sets of boxes, as the full `(N, M)` matrix.

    `a` `(N, 4)` and `b` `(M, 4)` are HBB xyxy boxes; `a` `(N, 4, 2)` and `b` `(M, 4, 2)` are OBB corners
    (flat `(N, 8)` is rejected: use `reshape(-1, 4, 2)`). The values equal supervision 0.32.3 and 0.33 bit for bit:
    `box_iou_batch` for HBB (float64 arithmetic, float32 result) and `oriented_box_iou_batch` for OBB
    (float64 result; when `a` and `b` are the same array object, the upper triangle is computed and mirrored,
    as supervision does). Boxes of any real dtype are computed in float64 (float32 input is converted exactly);
    integer coordinates beyond 2**53 raise `ValueError`. Inverted HBB boxes count as zero area.

    `out`, when given, is filled and returned: shape `(N, M)`, the result dtype (float32 for HBB, float64 for
    OBB), C-contiguous, not overlapping the inputs.
    """
    code = _metric_code(metric)
    same = isinstance(a, np.ndarray) and a is b
    pa, pb = _boxes(a, "a"), _boxes(b, "b")
    if pa.shape == (0,) and pb.shape == (0,):  # two empty lists: no kind, take the HBB default
        pa, pb = pa.reshape(0, 4), pb.reshape(0, 4)
    elif pa.shape == (0,) and pb.ndim in (2, 3):  # an empty list has no trailing shape: take the other's
        pa = pa.reshape((0,) + pb.shape[1:])
    elif pb.shape == (0,) and pa.ndim in (2, 3):
        pb = pb.reshape((0,) + pa.shape[1:])
    ka, kb = _kind_of(pa, "a"), _kind_of(pb, "b")
    if ka != kb:
        raise ValueError(f"a and b must have the same kind of shape, (N, 4) or (N, 4, 2), got {pa.shape} and {pb.shape}")
    _check_exact_integers(pa, pb, ka)
    n, m = pa.shape[0], pb.shape[0]
    result = np.float32 if ka == "hbb" else np.float64
    if out is not None:
        _check_out(out, (n, m), result, (a, b))
    else:
        out = np.empty((n, m), result)
    if n == 0 or m == 0:
        return out
    # float32 stays only when both sets are float32; everything else (integers, float16, mixed) is float64.
    dt = np.float32 if pa.dtype == np.float32 and pb.dtype == np.float32 else np.float64
    xa, xb = _contiguous(pa, dt, "a"), _contiguous(pb, dt, "b")
    suffix = "f32" if dt is np.float32 else "f64"
    if ka == "hbb":
        getattr(_core, f"box_iou_{suffix}")(xa, xb, code, out)
    else:
        getattr(_core, f"obb_iou_{suffix}")(xa, xb, code, same, out)
    return out
