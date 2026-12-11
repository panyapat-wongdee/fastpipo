"""Agent instructions: one AGENTS.md that every coding agent reads, CLAUDE.md importing it, no Kiro-only layout left."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Repository files, not the installed package: a cibuildwheel test run copies only tests/ and benchmarks/.
pytestmark = pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file(), reason="needs the repository checkout")

# Codex reads at most project_doc_max_bytes (32 KiB by default) of the instruction files.
CODEX_DEFAULT_MAX_BYTES = 32768


def test_agents_md_fits_codex_default():
    assert (ROOT / "AGENTS.md").stat().st_size < CODEX_DEFAULT_MAX_BYTES


def test_claude_md_imports_agents_md():
    lines = [line.strip() for line in (ROOT / "CLAUDE.md").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines[0] == "@AGENTS.md"


def test_agents_md_has_no_kiro_syntax():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "#[[" not in text
    assert not text.lstrip().startswith("---")


def test_no_live_kiro_paths():
    if not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    files = [f for f in files if f]
    assert not [f for f in files if f.startswith(".kiro/")]
    skip = {"docs/decisions.md", "CHANGELOG.md", "tests/python/test_agent_files.py"}
    offenders = []
    for name in files:
        if name in skip or name.startswith("specs/") or name.endswith((".ipynb", ".png", ".jpg")):
            continue
        path = ROOT / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if ".kiro/" in text or '".kiro"' in text:
            offenders.append(name)
    assert offenders == []
