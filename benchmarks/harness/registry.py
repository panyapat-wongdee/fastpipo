"""The benchmark registry: one decorated function per benchmark, grouped into suites by feature."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Level = Literal["kernel", "postprocess", "end_to_end"]
_NAME = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")
LEVELS = ("kernel", "postprocess", "end_to_end")


@dataclass
class Case:
    """One measured configuration: the variants to time (FastPiPo first, then each reference) and their check.

    ``check()`` returns ``"equal"`` or ``"ambiguous:<n>"`` and raises ``AssertionError`` on a mismatch. ``extra()``
    returns more measured fields (for example the share of a call spent inside a filter).
    """

    name: str
    config: dict[str, Any]
    variants: dict[str, Callable[..., Any]]
    setups: dict[str, Callable[[], tuple]] = field(default_factory=dict)
    check: Callable[[], str] | None = None
    sync_names: tuple[str, ...] = ()
    extra: Callable[[], dict[str, Any]] | None = None
    pairs: dict[str, str | list[str]] = field(default_factory=dict)  # FastPiPo variant -> its reference, for the ratio on the page
    repeats: int | None = None  # overrides the benchmark's repeats for this case (slow references run fewer)
    warmup: int | None = None

    def __post_init__(self):
        if not self.name:
            raise ValueError("a case needs a name (it is how the page and the equality message name it)")


@dataclass
class Context:
    """What a benchmark function receives."""

    params: dict[str, Any]
    device: str
    smoke: bool
    data: Callable[[str], Path]
    threads: int = 1


@dataclass(frozen=True)
class Benchmark:
    name: str
    level: Level
    needs: tuple[str, ...]
    suites: tuple[str, ...]
    params: dict[str, Any]
    quick_params: dict[str, Any]
    smoke_params: dict[str, Any]
    notes: str
    fn: Callable[[Context], Iterable[Case]]  # a generator frees each big case before the next is built


REGISTRY: dict[str, Benchmark] = {}


def benchmark(*, name, level, needs=("cpu",), suites=("full",), params=None, quick_params=None, smoke_params=None,
              notes=""):
    """Register ``fn(ctx) -> list[Case]`` under ``name`` (``<suite>.<what>.<input>``).

    ``needs`` holds ``"cpu"``, ``"gpu"`` and catalogue ids. The quick suite is for CPU-only benchmarks with no
    catalogue input, so it runs anywhere with ``requirements-quick.txt``. Every benchmark is in the full suite.
    """
    if not _NAME.match(name):
        raise ValueError(f"benchmark name {name!r} must look like <suite>.<what>.<input>: lower case, digits, _ and . only")
    if level not in LEVELS:
        raise ValueError(f"{name}: level must be one of {LEVELS}, got {level!r}")
    needs = tuple(needs)
    suites = tuple(dict.fromkeys((*suites, "full")))
    if "quick" in suites and needs != ("cpu",):
        raise ValueError(f"{name}: a quick benchmark may need only the CPU, got needs={needs}")

    def register(fn):
        if name in REGISTRY:
            raise ValueError(f"benchmark {name!r} is registered twice")
        REGISTRY[name] = Benchmark(name, level, needs, suites, dict(params or {}), dict(quick_params or {}),
                                   dict(smoke_params or {}), notes, fn)
        return fn

    return register


@contextlib.contextmanager
def isolated():
    """An empty registry for the duration of the block (tests)."""
    saved = dict(REGISTRY)
    REGISTRY.clear()
    try:
        yield REGISTRY
    finally:
        REGISTRY.clear()
        REGISTRY.update(saved)
