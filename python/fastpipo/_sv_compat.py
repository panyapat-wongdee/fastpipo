"""How `fastpipo.supervision` reaches supervision across releases (0.32.3 and 0.33 or later).

supervision 0.33.0 moved its overlap code from ``supervision.detection.utils.iou_and_nms`` to
``supervision.detection.overlap`` (the old module is deprecated and goes in 0.36.0), deprecated its public array
functions (``box_soft_non_max_suppression``, ...) in favor of the ``Detections`` methods, and changed the soft-NMS
rule. This module reads the installed version once, and finds helpers and kernels in whichever module holds them, so
that a call from FastPiPo never reaches a deprecated name and never warns the user. supervision stays a lazy,
optional import: nothing here imports it at module load.
"""

from __future__ import annotations

import functools
import importlib
import re
from collections.abc import Callable
from typing import Any

_MODERN_MODULES = (
    "supervision.detection.overlap.nms",
    "supervision.detection.overlap._fusion",
    "supervision.detection.overlap.iou",
)
_LEGACY_MODULES = ("supervision.detection.utils.iou_and_nms",)

#: kernel name -> (private name in the modern modules, public name in the legacy module)
_KERNELS = {
    "box_soft": ("_box_soft_non_max_suppression", "box_soft_non_max_suppression"),
    "obb_soft": ("_oriented_box_soft_non_max_suppression", "oriented_box_soft_non_max_suppression"),
    "box_wbf": ("_box_weighted_box_fusion", "box_weighted_box_fusion"),
}


@functools.lru_cache(maxsize=None)
def release() -> tuple[int, ...]:
    """The leading integers of the installed supervision version (``"0.33.0rc1"`` is ``(0, 33, 0)``); ``(0,)`` when
    supervision is not installed."""
    import importlib.metadata  # here, not at module level: it costs about as much as the rest of the adapter

    try:
        text = importlib.metadata.version("supervision")
    except importlib.metadata.PackageNotFoundError:
        return (0,)
    m = re.match(r"\d+(?:\.\d+)*", text)
    return tuple(int(p) for p in m.group(0).split(".")) if m else (0,)


def is_modern() -> bool:
    """True for supervision 0.33.0 and later: re-selecting soft-NMS, ``overlap_on=``, the ``overlap`` package."""
    return release() >= (0, 33, 0)


def soft_rule() -> str:
    """The ``fpp.soft_nms`` semantics that equals the installed supervision."""
    return "supervision" if is_modern() else "supervision_0_32"


def _modules() -> list[Any]:
    """The modules of the installed layout that import; one that a later release removed is skipped."""
    names = _MODERN_MODULES if is_modern() else _LEGACY_MODULES
    found = []
    for name in names:
        try:
            found.append(importlib.import_module(name))
        except ImportError:
            continue
    return found


def private(*names: str) -> list[Any] | None:
    """The supervision helpers called ``names``, each found in the first module of the installed layout that has it,
    or ``None`` when one is missing (a release that renamed it): the caller then hands the whole call to supervision."""
    modules = _modules()
    found = []
    for name in names:
        value = next((getattr(m, name) for m in modules if hasattr(m, name)), None)
        if value is None:
            return None
        found.append(value)
    return found


def kernel(name: str) -> Callable[..., Any]:
    """The array kernel ``name`` (``"box_soft"``, ``"obb_soft"``, ``"box_wbf"``) that does not warn: the private
    function of supervision 0.33 and later, the public function of 0.32.3. A release that dropped the private one
    falls back to the public function (which then warns, as the reference does)."""
    modern_name, legacy_name = _KERNELS[name]
    modules = _modules()
    for candidate in ((modern_name, legacy_name) if is_modern() else (legacy_name,)):
        for m in modules:
            if hasattr(m, candidate):
                return getattr(m, candidate)  # type: ignore[no-any-return]
    raise ImportError(f"supervision {'.'.join(map(str, release()))} has no {name} kernel")
