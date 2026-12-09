"""How fastpipo.supervision reads the installed supervision version (needs no supervision)."""

import importlib.metadata

import pytest

from fastpipo import _sv_compat


@pytest.mark.parametrize(
    "text,release,modern",
    [
        ("0.32.3", (0, 32, 3), False),
        ("0.32.3.post1", (0, 32, 3), False),
        ("0.33.0rc1", (0, 33, 0), True),
        ("0.33.1+local", (0, 33, 1), True),
        ("0.34.0", (0, 34, 0), True),
        ("1.0.0", (1, 0, 0), True),
    ],
)
def test_release_and_rule_follow_the_version_string(monkeypatch, text, release, modern):
    monkeypatch.setattr(importlib.metadata, "version", lambda dist: text)
    _sv_compat.release.cache_clear()
    try:
        assert _sv_compat.release() == release
        assert _sv_compat.is_modern() is modern
    finally:
        _sv_compat.release.cache_clear()


def test_a_missing_supervision_is_not_modern(monkeypatch):
    def missing(dist):
        raise importlib.metadata.PackageNotFoundError(dist)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    _sv_compat.release.cache_clear()
    try:
        assert _sv_compat.release() == (0,) and _sv_compat.is_modern() is False
    finally:
        _sv_compat.release.cache_clear()
