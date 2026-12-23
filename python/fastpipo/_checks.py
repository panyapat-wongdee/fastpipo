"""Shared argument validators for the native API.

One rule everywhere: a value of the wrong Python type raises ``TypeError``, a value of the right type
that is not allowed raises ``ValueError``. The drop-ins (``fastpipo.sahi``, ``fastpipo.supervision``,
``fastpipo.ensemble_boxes``) keep their reference library's own handling and do not use these checks
for the parameters they share with it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

_REAL = (int, float, np.integer, np.floating)
_INTEGER = (int, np.integer)
_BOOL = (bool, np.bool_)


def native_order(arr: np.ndarray) -> np.ndarray:
    """``arr`` in the machine's byte order. A big-endian float64 array is float64, not "another dtype"."""
    return arr if arr.dtype.isnative else arr.astype(arr.dtype.newbyteorder("="))


def check_bool(value, name: str) -> bool:
    """A real boolean: ``"no"`` or ``1`` must not silently count as True."""
    if not isinstance(value, _BOOL):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return bool(value)


def check_real_type(value, name: str) -> float:
    """A real number (``int``, ``float``, NumPy scalar; not a bool), as a float. NaN and inf pass."""
    if isinstance(value, _BOOL) or not isinstance(value, _REAL):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    return float(value)


def check_real(value, name: str) -> float:
    """A real number (see `check_real_type`). NaN raises ``ValueError``; +-inf passes."""
    out = check_real_type(value, name)
    if math.isnan(out):
        raise ValueError(f"{name} must not be NaN")
    return out


def check_threshold(value, name: str = "threshold") -> float:
    """A real number in [0, 1]."""
    out = check_real(value, name)
    if not 0.0 <= out <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return out


def check_int(value, name: str, minimum: int | None = None) -> int:
    """An integer (not a bool), at least ``minimum`` when given."""
    if isinstance(value, _BOOL) or not isinstance(value, _INTEGER):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return out


def check_option(value: object, name: str, choices: Sequence[str], *, lower: bool = False) -> Any:
    """One of ``choices`` (``str`` only). ``lower=True`` accepts any letter case."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    key = value.lower() if lower else value
    if key not in choices:
        listed = ", ".join(repr(c) for c in choices)
        raise ValueError(f"unknown {name} {value!r}; expected one of {listed}")
    return key
