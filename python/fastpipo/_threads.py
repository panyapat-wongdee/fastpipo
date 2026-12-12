"""The thread count of FastPiPo's C++ thread pool (v0.21).

The count is process-wide. ``set_num_threads`` sets it explicitly; otherwise the default is resolved once per
process (again in a forked child) by ``_default``, which the C++ core calls through the provider the bindings
install at import:

1. ``FASTPIPO_NUM_THREADS``, when set, is the count (strict: an invalid value raises ``ValueError`` when FastPiPo is
   imported).
2. Otherwise the physical cores available to the process, at most 8.
3. ``OMP_NUM_THREADS`` can only lower that (its first element; a value that does not parse is ignored).
4. When torch is already imported, at most ``torch.get_num_threads()`` (1 in a DataLoader worker). FastPiPo never
   imports torch.
"""

from __future__ import annotations

import logging
import os
import sys

from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._checks import check_int

__all__ = ["get_num_threads", "set_num_threads"]

_log = logging.getLogger("fastpipo")

_CAP = 8
_MAX = 1024  # fastpipo::detail::kMaxThreads


def _parse_strict(raw: str) -> int:
    text = raw.strip()
    try:
        value = int(text, 10)
    except ValueError:
        value = 0
    if not 1 <= value <= _MAX:
        raise ValueError(f"FASTPIPO_NUM_THREADS must be an integer between 1 and {_MAX}, got {raw!r}")
    return value


def _omp_limit(raw: str) -> int | None:
    first = raw.split(",", 1)[0].strip()
    try:
        value = int(first, 10)
    except ValueError:
        value = 0
    if value < 1:
        _log.debug("ignoring OMP_NUM_THREADS=%r: not a positive integer", raw)
        return None
    return value


def _default() -> int:
    """The default thread count (see the module docstring)."""
    explicit = os.environ.get("FASTPIPO_NUM_THREADS")
    if explicit is not None and explicit.strip() != "":
        return _parse_strict(explicit)
    count = max(1, min(int(_core.available_physical_cores()), _CAP))
    omp = os.environ.get("OMP_NUM_THREADS")
    if omp is not None and omp.strip() != "":
        limit = _omp_limit(omp)
        if limit is not None:
            count = min(count, limit)
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            limit = int(torch.get_num_threads())
        except Exception:  # a partly imported or replaced module: no limit
            limit = 0
        if limit >= 1:
            count = min(count, limit)
    return count


def set_num_threads(n: int) -> None:
    """Set the number of threads FastPiPo's C++ kernels use, for the whole process.

    An explicit count replaces the default (the physical cores available, at most 8, lowered by
    ``OMP_NUM_THREADS`` and by ``torch.get_num_threads()`` when torch is imported) and may exceed its cap.
    Results do not depend on the thread count. A call made while another call is using the threads runs on its
    own thread, and so does every input too small to gain from threads.

    Args:
        n: threads, 1 to 1024. ``1`` runs every kernel on the calling thread.

    Raises:
        TypeError: ``n`` is not an integer (a bool is not).
        ValueError: ``n`` is below 1 or above 1024.
    """
    n = check_int(n, "n", minimum=1)
    if n > _MAX:
        raise ValueError(f"n must be an integer <= {_MAX}, got {n!r}")
    _core.set_num_threads(n)


def get_num_threads() -> int:
    """The number of threads FastPiPo's C++ kernels use.

    The value of `set_num_threads` when it was called; otherwise ``FASTPIPO_NUM_THREADS`` when set; otherwise the
    default (the physical cores available to the process, at most 8, at most ``OMP_NUM_THREADS`` and, when torch
    is imported, at most ``torch.get_num_threads()``), resolved once per process.

    ``FASTPIPO_NUM_THREADS`` set to something other than an integer >= 1 makes ``import fastpipo`` raise
    ``ValueError``.
    """
    return int(_core.get_num_threads())


def _check_environment() -> None:
    """``FASTPIPO_NUM_THREADS`` is checked when FastPiPo is imported, so a bad value fails every program the same way
    (a check at the first parallel section would pass for small inputs and fail on large ones)."""
    explicit = os.environ.get("FASTPIPO_NUM_THREADS")
    if explicit is not None and explicit.strip() != "":
        _parse_strict(explicit)


_check_environment()
_core.set_default_provider()
