"""Classification post-processing: activation, top-k and multi-label thresholding."""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt

from . import _types
from ._api import _as_numeric
from ._checks import check_int, check_option
from ._result import ClassifyResult

_log = logging.getLogger("fastpipo")
_ACTIVATIONS = ("softmax", "sigmoid", "none")


def _top_classes(probs: np.ndarray, k: int) -> np.ndarray:
    """`np.argsort(-probs, kind="stable")[:, :k]` of `(B, K)` values, sorting only the k largest of a row."""
    picked = np.sort(np.argpartition(-probs, k - 1, axis=-1)[:, :k], axis=-1)
    values = np.take_along_axis(probs, picked, axis=-1)
    top = np.take_along_axis(picked, np.argsort(-values, axis=-1, kind="stable"), axis=-1)
    # a tie at the cut leaves the partition a choice; the stable sort takes the lowest class index
    tied = np.count_nonzero(probs >= values.min(axis=-1, keepdims=True), axis=-1) > k
    top[tied] = np.argsort(-probs[tied], axis=-1, kind="stable")[:, :k]
    return top


def classify(logits: npt.ArrayLike, *, activation: _types.Activation, top_k: int = 5) -> ClassifyResult:
    """Apply `activation` to `(K,)` or `(B, K)` logits and rank the classes.

    `activation` is required: "softmax", "sigmoid" or "none". `top_k` is clamped to K.
    Ties are ordered by ascending class index.
    """
    activation = check_option(activation, "activation", _ACTIVATIONS)
    top_k = check_int(top_k, "top_k", minimum=1)
    x = np.asarray(_as_numeric(logits, "logits"), order="C")  # the last bits of a sum depend on the memory layout
    if x.dtype not in (np.float32, np.float64):
        _log.debug("logits: converting dtype %s to float32", x.dtype)
        x = x.astype(np.float32)
    if x.ndim not in (1, 2):
        raise ValueError(f"logits must have shape (K,) or (B, K), got {x.shape}")
    if x.shape[-1] == 0:
        raise ValueError("logits must have at least one class")
    if not np.isfinite(x).all():
        raise ValueError("logits contain NaN or inf")
    if activation == "softmax":
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        probs = e / e.sum(axis=-1, keepdims=True)
    elif activation == "sigmoid":
        with np.errstate(over="ignore"):  # exp overflows to inf for logits below about -88; 1 / inf is 0
            probs = 1 / (1 + np.exp(-x))
    else:
        probs = x.copy()
    probs = probs.astype(x.dtype, copy=False)
    k = min(int(top_k), x.shape[-1])
    order = None
    if 4 * k >= x.shape[-1] or x.size < 2000:  # a plain sort is as fast, and `above` can use it
        order = np.argsort(-probs, axis=-1, kind="stable").astype(np.int64)
        top = order[..., :k]
    else:
        top = _top_classes(probs.reshape(-1, x.shape[-1]), k).astype(np.int64).reshape(x.shape[:-1] + (k,))
    idx = np.ascontiguousarray(top)
    return ClassifyResult._build(probs, idx, np.take_along_axis(probs, idx, axis=-1), order)
