"""The version helper of the goldens (needs no reference library)."""

import importlib.metadata

import pytest
import versions


@pytest.mark.parametrize(
    "text,expected",
    [("0.33.0rc1", (0, 33, 0)), ("0.33.1+local", (0, 33, 1)), ("0.32.3.post1", (0, 32, 3)), ("2.15.0+cpu", (2, 15, 0))],
)
def test_release_parses(monkeypatch, text, expected):
    monkeypatch.setattr(importlib.metadata, "version", lambda dist: text)
    assert versions.release("anything") == expected


def test_release_of_a_missing_distribution_is_none():
    assert versions.release("fastpipo-no-such-distribution") is None
