"""Version strings that must move together on a version bump (repository files, not the installed package).

A version bump changes every file of ``_CURRENT`` (``CONTRIBUTING.md``, "Releasing", points here). ``CITATION.cff`` and
the README status name the newest released version, so they move with the release commit that dates the CHANGELOG
heading."""

import json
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


def _minor():
    return ".".join(_version().split(".")[:2])


def _read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def _notebook_output(rel):
    cells = json.loads(_read(rel))["cells"]
    return "".join("".join(o.get("text", "")) for c in cells if c["cell_type"] == "code" for o in c.get("outputs", []))


# (file, the text it must contain); the patterns find the version that is there when the check fails.
_CURRENT = [
    ("CMakeLists.txt", lambda: f"project(fastpipo VERSION {_version()} ", r"project\(fastpipo VERSION (\S+)"),
    ("python/fastpipo/__init__.py", lambda: f'__version__ = "{_version()}"', r'__version__ = "([^"]+)"'),
    ("src/bindings/module.cpp", lambda: f'return "{_version()}";', r'm\.def\("version", \[\] \{ return "([^"]+)"'),
    ("tests/python/test_greedy_nmm_validation.py", lambda: f'== "{_version()}"', r'__version__ == "([^"]+)"'),
    ("docs/architecture.md", lambda: f"(version {_version()})", r"\(version ([0-9.]+)\)"),
    # The installed CMake package is SameMinorVersion-compatible: a consumer asking for another minor fails.
    ("tests/cmake/consumer/CMakeLists.txt", lambda: f"find_package(fastpipo {_minor()} ", r"find_package\(fastpipo (\S+)"),
    ("docs/guide/cpp.md", lambda: f"find_package(fastpipo {_minor()} ", r"find_package\(fastpipo (\S+)"),
    ("docs/guide/cpp.md", lambda: f"a request for {_minor()} accepts {_minor()}.x only", r"a request for (\S+)"),
]


@pytest.mark.parametrize("rel, expected, found", _CURRENT, ids=[f"{r}-{i}" for i, (r, _, _) in enumerate(_CURRENT)])
def test_file_names_the_current_version(rel, expected, found):
    text = _read(rel)
    m = re.search(found, text)
    assert expected() in text, f"{rel} names {m.group(1) if m else 'no version'}, pyproject.toml {_version()}"


def test_getting_started_notebook_prints_the_current_version():
    # The first cell prints `fpp.__version__`; its stored output is what the site shows.
    out = _notebook_output("docs/examples/getting-started.ipynb")
    m = re.search(r"FastPiPo (\S+)", out)
    assert m and m.group(1) == _version()


def _newest_dated_release():
    m = re.search(r"(?m)^## (\d+\.\d+\.\d+) - (\d{4}-\d{2}-\d{2})$", _read("CHANGELOG.md"))
    return m.group(1), m.group(2)


def test_citation_names_the_newest_release():
    version, date = _newest_dated_release()
    text = _read("CITATION.cff")
    assert re.search(r"(?m)^version: (\S+)$", text).group(1) == version
    assert re.search(r"(?m)^date-released: '?(\S+?)'?$", text).group(1) == date


def test_readme_status_names_the_newest_release():
    version, _ = _newest_dated_release()
    assert re.search(r"\*\*Status:\*\* (\d+\.\d+\.\d+)", _read("README.md")).group(1) == version


def test_unreleased_changelog_section_is_the_current_version():
    # The first heading is the version in pyproject.toml: undated until its release commit dates it.
    first = re.search(r"(?m)^## (\d+\.\d+\.\d+) - (\S+)$", _read("CHANGELOG.md"))
    assert first.group(1) == _version()
