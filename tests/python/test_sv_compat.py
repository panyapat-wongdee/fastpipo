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


def test_a_module_that_a_later_release_removes_does_not_hide_the_others(monkeypatch):
    """`private` and `kernel` look in several modules; one that cannot be imported must not raise ImportError."""
    import importlib

    pytest.importorskip("supervision")
    if not _sv_compat.is_modern():
        pytest.skip("the module list of supervision 0.33 and later")
    real = importlib.import_module

    def without_fusion(name, *args, **kwargs):
        if name.endswith("overlap._fusion"):  # a module of the list that a later release could drop
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", without_fusion)
    assert _sv_compat.private("_validate_sigma") is not None
    assert callable(_sv_compat.kernel("box_soft"))
    assert _sv_compat.private("_name_nobody_defines") is None
    assert _sv_compat.private("_validate_fusion_boxes") is None  # lived in the module that is gone
