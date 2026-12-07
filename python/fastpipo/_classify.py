"""Classification post-processing: activation, top-k and multi-label thresholding."""

from __future__ import annotations

import logging

import numpy as np

from ._result import ClassifyResult

_log = logging.getLogger("fastpipo")
_ACTIVATIONS = ("softmax", "sigmoid", "none")


def classify(logits, *, activation: str, top_k: int = 5) -> ClassifyResult:
    """Apply `activation` to `(K,)` or `(B, K)` logits and rank the classes.

    `activation` is required: "softmax", "sigmoid" or "none". `top_k` is clamped to K.
    Ties are ordered by ascending class index.
    """
    if activation not in _ACTIVATIONS:
        raise ValueError(f"activation must be one of {_ACTIVATIONS}, got {activation!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
    x = np.asarray(logits)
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
    order = np.argsort(-probs, axis=-1, kind="stable").astype(np.int64)
    k = min(int(top_k), x.shape[-1])
    idx = np.ascontiguousarray(order[..., :k])
    return ClassifyResult._build(probs, idx, np.take_along_axis(probs, idx, axis=-1), order)
