"""What the installed reference libraries do, read once, so that one golden file passes on the newest pins and on the
legacy pins (``requirements-legacy.txt``). Every function imports its library lazily; a missing library gives ``None``
or the old behavior, never an exception."""

from __future__ import annotations

import functools
import importlib.metadata
import re


def release(dist: str) -> tuple[int, ...] | None:
    """The leading integers of the installed version: ``"0.33.0rc1"`` is ``(0, 33, 0)``; ``None`` if not installed."""
    try:
        text = importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None
    m = re.match(r"\d+(?:\.\d+)*", text)
    return tuple(int(p) for p in m.group(0).split(".")) if m else None


@functools.lru_cache(maxsize=None)
def sahi_semantics() -> str:
    """The ``semantics`` whose merge rule the installed SAHI follows, from its version (the adapter reads SAHI's code)."""
    rel = release("sahi")
    if rel is None or rel >= (0, 16, 0):
        return "sahi"
    return "sahi_0_15" if rel >= (0, 14, 2) else "sahi_0_14_1"


@functools.lru_cache(maxsize=None)
def sv_033() -> bool:
    """True when the installed supervision is 0.33.0 or later (soft-NMS re-selects, exact mask union)."""
    rel = release("supervision")
    return rel is not None and rel >= (0, 33, 0)


def sv_soft_semantics() -> str:
    """The ``fpp.soft_nms`` semantics that equals the installed supervision: its soft-NMS re-selects from 0.33.0."""
    return "supervision" if sv_033() else "supervision_0_32"


@functools.lru_cache(maxsize=None)
def torch_bilinear_exact() -> bool:
    """True when torch's CPU bilinear computes the source index without an FMA (torch 2.15.0 and later)."""
    rel = release("torch")
    return rel is not None and rel >= (2, 15, 0)


@functools.lru_cache(maxsize=None)
def ultralytics_max_det() -> int:
    """The ``max_det`` that Ultralytics' ``non_max_suppression`` and ``predict`` use when none is given."""
    try:
        from ultralytics.utils import PREDICT_MAX_DET
    except ImportError:
        return 300
    return int(PREDICT_MAX_DET)
