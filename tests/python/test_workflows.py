"""Every CI job that runs the Python tests has what the reference-based goldens need."""

import re
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def jobs(path):
    """`{job name: text}` of a workflow file (jobs sit at two spaces of indent under `jobs:`)."""
    text = path.read_text(encoding="utf-8")
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\s*$", body, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def test_jobs_that_run_the_python_tests_download_the_mmpose_wheel():
    if not WORKFLOWS.is_dir():
        pytest.skip("the workflows are not part of this source tree (sdist)")
    checked = 0
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for name, text in jobs(path).items():
            runs_tests = "pytest tests/python" in text and "--ignore=tests/python/golden" not in text
            if not runs_tests:
                continue
            checked += 1
            assert "requirements-mmpose.txt" in text, f"{path.name}: job {name!r} runs the goldens without the mmpose wheel"
            assert "FASTPIPO_MMPOSE_WHEEL" in text, f"{path.name}: job {name!r} does not export FASTPIPO_MMPOSE_WHEEL"
            assert "requirements-rtmlib.txt" in text, f"{path.name}: job {name!r} runs the goldens without the rtmlib wheel"
            assert "FASTPIPO_RTMLIB_WHEEL" in text, f"{path.name}: job {name!r} does not export FASTPIPO_RTMLIB_WHEEL"
    assert checked >= 7


def test_the_required_references_name_mmpose_where_the_wheel_is_downloaded():
    if not WORKFLOWS.is_dir():
        pytest.skip("the workflows are not part of this source tree (sdist)")
    for path in sorted(WORKFLOWS.glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"FASTPIPO_REQUIRE_REFERENCES:\s*(\S*)", text):
            value = match.group(1).strip('"')
            if value in ("", "all"):
                continue
            assert "mmpose" in value.split(","), f"{path.name}: {value!r} lacks mmpose"
            assert "rtmlib" in value.split(","), f"{path.name}: {value!r} lacks rtmlib"
