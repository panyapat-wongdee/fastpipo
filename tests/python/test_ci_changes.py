"""tools/ci_changes.py: which pushes skip which CI jobs (v0.22)."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not (ROOT / "tools" / "ci_changes.py").is_file(), reason="needs the repository checkout")


@pytest.fixture(scope="module")
def cc():
    spec = importlib.util.spec_from_file_location("ci_changes", ROOT / "tools" / "ci_changes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "files",
    [
        ["README.md"],
        ["docs/guide/tiling.md", "docs/api/merge.md", "CHANGELOG.md"],
        ["specs/v0.22-open-source/tasks.md", "AGENTS.md", "mkdocs.yml", ".github/ISSUE_TEMPLATE/bug.yml"],
    ],
)
def test_documentation_only(cc, files):
    assert cc.classify(files) == {"code": False, "native": False}


@pytest.mark.parametrize(
    "files",
    [
        ["python/fastpipo/_api.py"],
        ["README.md", "tests/python/test_nms_cases.py"],
        ["requirements-test.txt"],
        [".github/workflows/release.yml"],
        ["benchmarks/harness/runner.py"],
    ],
)
def test_python_code_is_not_native(cc, files):
    assert cc.classify(files) == {"code": True, "native": False}


@pytest.mark.parametrize(
    "path",
    ["src/core/merge.cpp", "include/fastpipo/merge.hpp", "CMakeLists.txt", "tests/cpp/test_hbb.cpp", "pyproject.toml",
     "requirements-build.txt", "LICENSES/nanobind.txt", ".github/workflows/ci.yml"],
)
def test_native(cc, path):
    assert cc.classify([path]) == {"code": True, "native": True}


def test_unknown_runs_everything(cc):
    assert cc.classify(None) == {"code": True, "native": True}
    assert cc.changed_files("workflow_dispatch", "abc", "HEAD") is None
    assert cc.changed_files("schedule", "abc", "HEAD") is None
    assert cc.changed_files("push", "", "HEAD") is None
    assert cc.changed_files("push", "0" * 40, "HEAD") is None  # first push of a branch


def test_a_base_that_is_not_in_the_clone_runs_everything(cc):
    if not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    assert cc.changed_files("push", "1" * 40, "HEAD") is None


def test_diff_against_a_real_commit(cc):
    if not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert cc.changed_files("push", head, head) == []
    assert cc.classify([]) == {"code": False, "native": False}
