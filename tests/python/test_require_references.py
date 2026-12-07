"""FASTPIPO_REQUIRE_REFERENCES turns a skipped import of a reference library into a failure."""
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST = (Path(__file__).parent / "conftest.py").read_text(encoding="utf-8")

IMPORT_SKIP = """
import pytest

def test_needs_missing_module():
    pytest.importorskip("not_a_module_xyz")
"""
OTHER_SKIP = """
import pytest

def test_needs_a_model():
    pytest.skip("no VD_MODEL")
"""
MODULE_LEVEL = """
import pytest

pytest.importorskip("not_a_module_xyz")

def test_never_collected():
    pass
"""


def run(pytester, monkeypatch, required, source):
    pytester.makeconftest(CONFTEST)
    pytester.makepyfile(test_case=source)
    if required is None:
        monkeypatch.delenv("FASTPIPO_REQUIRE_REFERENCES", raising=False)
    else:
        monkeypatch.setenv("FASTPIPO_REQUIRE_REFERENCES", required)
    return pytester.runpytest_subprocess("-p", "no:cacheprovider", "-q")


@pytest.mark.parametrize("required", ["not_a_module_xyz", "all", "sahi, not_a_module_xyz"])
def test_required_import_skip_fails(pytester, monkeypatch, required):
    run(pytester, monkeypatch, required, IMPORT_SKIP).assert_outcomes(failed=1)


def test_other_modules_stay_skipped(pytester, monkeypatch):
    run(pytester, monkeypatch, "sahi", IMPORT_SKIP).assert_outcomes(skipped=1)


def test_unset_keeps_skips(pytester, monkeypatch):
    run(pytester, monkeypatch, None, IMPORT_SKIP).assert_outcomes(skipped=1)


@pytest.mark.parametrize("required", ["all", "not_a_module_xyz"])
def test_skip_that_is_not_an_import_stays_skipped(pytester, monkeypatch, required):
    run(pytester, monkeypatch, required, OTHER_SKIP).assert_outcomes(skipped=1)


def test_module_level_import_skip_fails(pytester, monkeypatch):
    run(pytester, monkeypatch, "not_a_module_xyz", MODULE_LEVEL).assert_outcomes(errors=1)
    run(pytester, monkeypatch, None, MODULE_LEVEL).assert_outcomes(skipped=1)
