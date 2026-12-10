"""supervision's reference array functions, found where the installed release keeps them and without a deprecated
name: the private kernel of 0.33 and later (`_box_soft_non_max_suppression`) when there is one, else the public
function. supervision 0.33 deprecates its public array functions and the old modules (removed in 0.36.0); the goldens
call these helpers instead. `OverlapMetric`, `CompactMask`, `InferenceSlicer`, `crop_image` and the IoU matrices are
importable from the top-level `supervision` in both releases."""

from __future__ import annotations

from fastpipo import _sv_compat


def ref(name: str):
    """The function `name` of supervision's overlap code (for example ``"box_soft_non_max_suppression"``)."""
    modules = _sv_compat._modules()
    candidates = ("_" + name, name) if _sv_compat.is_modern() else (name,)
    for candidate in candidates:
        for module in modules:
            if hasattr(module, candidate):
                return getattr(module, candidate)
    raise ImportError(f"supervision {'.'.join(map(str, _sv_compat.release()))} has no {name}")
