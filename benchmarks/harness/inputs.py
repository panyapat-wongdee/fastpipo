"""Where the benchmark inputs live and whether they are there.

The catalogue (``catalogue.py``, with ``fetch.py``) fills the cache directory; this module only looks.
"""

from __future__ import annotations

import os
from pathlib import Path


def cache_dir() -> Path:
    """``FASTPIPO_BENCH_DATA``, else the user cache directory (never inside the repository)."""
    env = os.environ.get("FASTPIPO_BENCH_DATA")
    if env:
        return Path(env).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "fastpipo-bench"
    return Path.home() / ".cache" / "fastpipo-bench"


DEVICE = "cpu"  # set by the runner: derived inputs are keyed by the device they were captured on


def available(source_id: str) -> bool:
    """True when the input was fetched and verified (its ``.ok`` marker exists); a derived input when its sources are."""
    from . import derived
    from .catalogue import CATALOGUE

    source = CATALOGUE.get(source_id)
    if source is not None and source.kind == "derived":
        return derived.sources_available(source_id)
    return (cache_dir() / source_id / ".ok").is_file()


def path(source_id: str) -> Path:
    """The directory of a fetched input. Raises ``FileNotFoundError`` with the fetch command when it is missing."""
    from . import derived
    from .catalogue import CATALOGUE

    source = CATALOGUE.get(source_id)
    if source is not None and source.kind == "derived":
        return derived.resolve(source_id, device=DEVICE)
    if not available(source_id):
        raise FileNotFoundError(
            f"input {source_id!r} is not in {cache_dir()}; run: python benchmarks/run.py fetch {source_id} --accept-license"
        )
    return cache_dir() / source_id
