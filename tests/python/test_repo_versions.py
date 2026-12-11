"""Version strings that must move together on a version bump (repository files, not the installed package)."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# A cibuildwheel test run copies only tests/ and benchmarks/, so these skip there.
pytestmark = pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file(), reason="needs the repository checkout")


def _version():
    # tomllib is Python 3.11+, and the test matrix starts at 3.10: read the one top-level `version =` line.
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'(?m)^version\s*=\s*"([^"]+)"', text).group(1)


def test_cmake_consumer_requests_the_current_minor_version():
    # The installed package is SameMinorVersion-compatible: a consumer asking for the previous minor fails in CI.
    text = (ROOT / "tests" / "cmake" / "consumer" / "CMakeLists.txt").read_text(encoding="utf-8")
    asked = re.search(r"find_package\(fastpipo\s+([0-9.]+)", text).group(1)
    assert asked == ".".join(_version().split(".")[:2])


def test_core_module_version_string_matches():
    text = (ROOT / "src" / "bindings" / "module.cpp").read_text(encoding="utf-8")
    assert f'return "{_version()}";' in text
