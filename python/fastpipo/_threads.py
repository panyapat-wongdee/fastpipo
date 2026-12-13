"""The thread count of FastPiPo's C++ thread pool (v0.21).

The count is process-wide. ``set_num_threads`` sets it explicitly; otherwise the default is resolved once per
process (again in a forked child) by ``_default``, which the C++ core calls through the provider the bindings
install at import: ``FASTPIPO_NUM_THREADS`` when it is set (strict: an invalid value raises ``ValueError`` when
FastPiPo is imported), otherwise 1. Threads are opt-in: at 8 threads a short call after a pause ran on clocked-down
cores and was slower than 1 thread (``docs/decisions.md``, 13 Dec 2026).
"""

from __future__ import annotations

import os

from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from ._checks import check_int

__all__ = ["get_num_threads", "set_num_threads"]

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


def _default() -> int:
    """The default thread count (see the module docstring)."""
    explicit = os.environ.get("FASTPIPO_NUM_THREADS")
    if explicit is not None and explicit.strip() != "":
        return _parse_strict(explicit)
    return 1


def set_num_threads(n: int) -> None:
    """Set the number of threads FastPiPo's C++ kernels use, for the whole process.

    The default is 1 (or ``FASTPIPO_NUM_THREADS``). The benchmarks measured 8 threads; ``docs/guide/threads.md``
    says which calls gained and which lost. Results do not depend on the thread count. A call made while another
    call is using the threads runs on its own thread, and so does every input too small to gain from threads.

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

    The value of `set_num_threads` when it was called; otherwise ``FASTPIPO_NUM_THREADS`` when set; otherwise 1.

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
