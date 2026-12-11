"""The example notebooks as committed files (no execution; tools/run_notebooks.py and the notebooks workflow run them).

Each one is valid nbformat 4, opens with its task and run time, holds the outputs of one clean run without errors or
local paths, stays small, and credits every asset it downloads.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# These tests check repository files (tools/, docs/, README.md), not the installed package. A cibuildwheel test run
# copies only tests/ and benchmarks/ next to the wheel, so they skip there; the `test` jobs run them on the checkout.
pytestmark = pytest.mark.skipif(not (ROOT / "docs" / "examples" / "_assets.py").is_file(), reason="needs the repository checkout")
EXAMPLES = ROOT / "docs" / "examples"
NOTEBOOKS = ("getting-started", "tiled-detection", "oriented-boxes", "fusion-and-tta", "preprocessing", "decoding",
             "classification-and-masks", "keypoints-and-pose", "ultralytics-tiling")
MAX_BYTES = 1_500_000
LOCAL_PATHS = ("/home/", "\\Users\\", "/Users/", "/tmp/", "C:\\")


def _assets():
    spec = importlib.util.spec_from_file_location("_assets", EXAMPLES / "_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(name):
    path = EXAMPLES / f"{name}.ipynb"
    assert path.is_file(), f"{name}.ipynb is missing: every task of the README links its notebook"
    return path, json.loads(path.read_text(encoding="utf-8"))


def _text(cell):
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def _output_text(cell):
    parts = []
    for out in cell.get("outputs", []):
        for key in ("text", "traceback"):
            if key in out:
                parts.append("".join(out[key]) if isinstance(out[key], list) else out[key])
        for mime, value in out.get("data", {}).items():
            if mime.startswith("text/"):
                parts.append("".join(value) if isinstance(value, list) else value)
    return "\n".join(parts)


def test_exactly_the_nine_notebooks():
    found = {p.stem for p in EXAMPLES.glob("*.ipynb")}
    assert found == set(NOTEBOOKS), found ^ set(NOTEBOOKS)


def test_readme_and_site_link_every_notebook():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for name in NOTEBOOKS:
        assert f"examples/{name}.ipynb" in nav, name
        assert f"docs/examples/{name}.ipynb" in readme, name


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_is_committed_with_clean_outputs(name):
    path, nb = _load(name)
    assert nb["nbformat"] == 4
    assert path.stat().st_size <= MAX_BYTES, f"{name}: {path.stat().st_size} bytes"
    cells = nb["cells"]
    assert cells[0]["cell_type"] == "markdown"
    first = _text(cells[0])
    assert "Runs in about" in first and re.search(r"^\*{0,2}Task:", first, re.M), name
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        assert cell.get("execution_count") is not None, f"{name}: cell {i} was not executed"
        for out in cell.get("outputs", []):
            assert out["output_type"] != "error", f"{name}: cell {i} failed"
        text = _output_text(cell)
        for local in LOCAL_PATHS:
            assert local not in text, f"{name}: cell {i} output shows a local path ({local})"


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_every_fetched_asset_is_credited(name):
    _, nb = _load(name)
    source = "\n".join(_text(c) for c in nb["cells"] if c["cell_type"] == "code")
    assets = _assets()
    for asset in set(re.findall(r"fetch\(\s*[\"']([^\"']+)[\"']", source)):
        assert asset in assets.ASSETS, f"{name}: unknown asset {asset!r}"
        assert re.search(rf"credit\(\s*[\"']{re.escape(asset)}[\"']", source), f"{name}: {asset} is not credited"


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_no_dota_or_visdrone(name):
    _, nb = _load(name)
    text = json.dumps(nb).lower()
    assert not re.search(r"\bdota", text) and "visdrone" not in text, name
