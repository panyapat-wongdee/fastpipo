import os
import re
import sys
from pathlib import Path

import pytest

# Make `benchmarks.datasets` importable from tests without installing it.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# hypothesis profiles: "ci" is deterministic and bounded; "explore" is for local bug hunting
# (HYPOTHESIS_PROFILE=explore pytest tests/python/property).
try:
    import os

    from hypothesis import HealthCheck, settings

    settings.register_profile(
        "ci", derandomize=True, max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow]
    )
    settings.register_profile("explore", max_examples=1000, deadline=None)
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))
except ImportError:  # hypothesis is only needed by tests/python/property/test_invariants.py
    pass


# FASTPIPO_REQUIRE_REFERENCES: comma-separated top-level module names, or "all". A skip caused by a failed
# import of one of them (pytest.importorskip) becomes a failure, so CI cannot pass with a reference library
# missing. Skips for any other reason (no model file, wrong platform) stay skips.
_IMPORT_SKIP = re.compile(r"could not import '([^']+)'")


def _required():
    raw = os.environ.get("FASTPIPO_REQUIRE_REFERENCES", "")
    return {part.strip() for part in raw.split(",") if part.strip()}


def _missing_required(report):
    required = _required()
    if not required or not report.skipped:
        return None
    found = _IMPORT_SKIP.search(str(report.longrepr))
    if found is None:
        return None
    module = found.group(1).split(".")[0]
    return module if ("all" in required or module in required) else None


def _fail_on_required_skip(report):
    module = _missing_required(report)
    if module is not None:
        report.outcome = "failed"
        report.longrepr = f"required reference '{module}' is not installed (FASTPIPO_REQUIRE_REFERENCES)"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    _fail_on_required_skip(outcome.get_result())


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    _fail_on_required_skip(outcome.get_result())
