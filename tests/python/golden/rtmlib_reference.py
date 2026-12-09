"""The rtmlib 0.0.16 reference for the top-down goldens. The loader lives in benchmarks/harness/rtmlib_reference.py (the
benchmarks use it too); here an unavailable reference is a skip, which the FASTPIPO_REQUIRE_REFERENCES hook turns into a
failure in CI."""

from __future__ import annotations

import pytest

from benchmarks.harness import rtmlib_reference as _impl

WHEEL_SHA256 = _impl.WHEEL_SHA256
tool = _impl.tool


def load():
    try:
        return _impl.load()
    except _impl.ReferenceUnavailable as exc:
        pytest.skip(f"could not import 'rtmlib': {exc}")
