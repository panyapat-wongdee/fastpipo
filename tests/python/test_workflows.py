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


_MODEL_RUNTIMES = re.compile(r"importorskip\(\s*['\"](torch|torchvision|ultralytics|transformers)['\"]")


def test_golden_ml_runs_every_test_that_needs_a_model_runtime():
    """golden-ml runs tests/python/golden and the listed files only (v0.22): a test outside golden/ that skips without
    a model runtime must be listed, or it would run nowhere."""
    if not WORKFLOWS.is_dir():
        pytest.skip("the workflows are not part of this source tree (sdist)")
    text = jobs(WORKFLOWS / "ci.yml")["golden-ml"]
    tests = Path(__file__).resolve().parent
    needing = sorted(p.relative_to(tests.parents[1]).as_posix() for p in tests.rglob("test_*.py")
                     if "golden" not in p.relative_to(tests).parts and _MODEL_RUNTIMES.search(p.read_text(encoding="utf-8")))
    assert needing, "expected some tests outside golden/ to need a model runtime"
    missing = [path for path in needing if path not in text]
    assert not missing, f"add to the golden-ml test list in ci.yml: {missing}"


def test_xdist_runs_also_run_the_wallclock_guards_serially():
    """A job that runs the suite with `-n auto -m "not wallclock"` also runs `-m wallclock` without xdist."""
    if not WORKFLOWS.is_dir():
        pytest.skip("the workflows are not part of this source tree (sdist)")
    checked = 0
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for name, text in jobs(path).items():
            if '-m "not wallclock"' not in text:
                continue
            checked += 1
            serial = [line for line in text.splitlines() if "-m wallclock" in line]
            assert serial, f"{path.name}: job {name!r} never runs the wallclock guards"
            assert all("-n " not in line for line in serial), f"{path.name}: job {name!r} runs the guards under xdist"
    assert checked >= 6


def test_matrix_jobs_are_not_skipped_as_a_whole():
    """A matrix job skipped by a job-level `if` reports no per-leg check names, so a required check such as
    `test (py3.11, numpy <2.6)` would wait forever. Matrix jobs that depend on `changes` skip their steps instead."""
    if not WORKFLOWS.is_dir():
        pytest.skip("the workflows are not part of this source tree (sdist)")
    for name, text in jobs(WORKFLOWS / "ci.yml").items():
        if "matrix:" not in text or "needs: [changes]" not in text:
            continue
        header = text.split("    steps:", 1)[0]
        assert "\n    if:" not in header, f"ci.yml: matrix job {name!r} has a job-level if"
        assert "RUN: ${{" in header, f"ci.yml: matrix job {name!r} does not compute RUN"
        steps = text.split("    steps:", 1)[1]
        for step in re.split(r"\n      - ", steps)[1:]:
            assert "env.RUN == 'true'" in step or "matrix.python == '3.12' && matrix.numpy == '<2.6'" in step, (
                f"ci.yml: a step of {name!r} runs even when RUN is false: {step.splitlines()[0]}")
