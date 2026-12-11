"""The mkdocs hook (tools/mkdocs_hooks.py): root files on the site, link targets rewritten, nothing else changed.

Only the pure functions are tested here, so mkdocs need not be installed.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# These tests check repository files (tools/, docs/, README.md), not the installed package. A cibuildwheel test run
# copies only tests/ and benchmarks/ next to the wheel, so they skip there; the `test` jobs run them on the checkout.
pytestmark = pytest.mark.skipif(not (ROOT / "tools" / "mkdocs_hooks.py").is_file(), reason="needs the repository checkout")
GH = "https://github.com/panyapat-wongdee/fastpipo/blob/v0.19.0/"


@pytest.fixture(scope="module")
def hook():
    spec = importlib.util.spec_from_file_location("mkdocs_hooks", ROOT / "tools" / "mkdocs_hooks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_root_files(hook):
    assert hook.ROOT_FILES == {"README.md": "index.md", "CHANGELOG.md": "changelog.md",
                               "CONTRIBUTING.md": "contributing.md", "benchmarks/README.md": "benchmarks/suite.md",
                               "benchmarks/DATA.md": "benchmarks/data.md"}


def test_site_link_docs_target(hook):
    assert hook.site_link("README.md", "docs/semantics.md#ties", "0.19.0") == "semantics.md#ties"
    assert hook.site_link("docs/guide/tiling.md", "../semantics.md", "0.19.0") == "../semantics.md"
    assert hook.site_link("README.md", "docs/guide/tiling.md", "0.19.0") == "guide/tiling.md"
    assert hook.site_link("benchmarks/README.md", "../docs/semantics.md", "0.19.0") == "../semantics.md"


def test_site_link_root_file(hook):
    assert hook.site_link("docs/guide/x.md", "../../CHANGELOG.md", "0.19.0") == "../changelog.md"
    assert hook.site_link("README.md", "benchmarks/README.md", "0.19.0") == "benchmarks/suite.md"
    assert hook.site_link("README.md", "benchmarks/DATA.md#licenses", "0.19.0") == "benchmarks/data.md#licenses"
    assert hook.site_link("benchmarks/README.md", "DATA.md", "0.19.0") == "data.md"
    assert hook.site_link("benchmarks/README.md", "../README.md", "0.19.0") == "../index.md"


def test_site_link_outside_site(hook):
    assert hook.site_link("README.md", "LICENSE", "0.19.0") == GH + "LICENSE"
    assert hook.site_link("README.md", "tests/python/golden/", "0.19.0") == GH + "tests/python/golden/"
    assert hook.site_link("docs/guide/x.md", "../../python/fastpipo/_api.py#L10", "0.19.0") == (
        GH + "python/fastpipo/_api.py#L10")


def test_site_link_external_unchanged(hook):
    for target in ("https://example.org/a.md", "mailto:a@b.c", "#x", "http://images.cocodataset.org/x.jpg"):
        assert hook.site_link("README.md", target, "0.19.0") == target


def test_rewrite_changes_only_link_targets(hook):
    text = ("See [semantics](docs/semantics.md) and ![logo](docs/x.png), [the license](LICENSE \"MIT\").\n"
            "```text\n[not a link](LICENSE)\n```\n`[code](LICENSE)` stays.\n"
            "[ref]: tests/python/golden/\n")
    out = hook.rewrite_links("README.md", text, "0.19.0")
    assert "[semantics](semantics.md)" in out and "![logo](x.png)" in out
    assert f"[the license]({GH}LICENSE \"MIT\")" in out
    assert "```text\n[not a link](LICENSE)\n```" in out and "`[code](LICENSE)` stays." in out
    assert f"[ref]: {GH}tests/python/golden/" in out
    assert hook.rewrite_links("README.md", "no links here\n", "0.19.0") == "no links here\n"
    # code inside the link text does not hide the link
    assert hook.rewrite_links("benchmarks/README.md", "[`DATA.md`](DATA.md) lists", "0.19.0") == "[`DATA.md`](data.md) lists"


def test_version_from_pyproject(hook):
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{hook.project_version()}"' in text


def test_site_link_absolute_repo_url_of_a_site_file(hook):
    """The README is also the PyPI page, where relative links break, so it may link with GitHub URLs of main; the
    site turns those into its own pages and leaves other files at GitHub."""
    base = "https://github.com/panyapat-wongdee/fastpipo/blob/main/"
    assert hook.site_link("README.md", base + "docs/guide/tiling.md#sahi", "0.19.0") == "guide/tiling.md#sahi"
    assert hook.site_link("README.md", base + "CHANGELOG.md", "0.19.0") == "changelog.md"
    assert hook.site_link("docs/guide/x.md", base + "docs/semantics.md", "0.19.0") == "../semantics.md"
    tree = "https://github.com/panyapat-wongdee/fastpipo/tree/main/docs/examples/"
    assert hook.site_link("README.md", tree, "0.19.0") == tree


def test_notebook_links_become_site_pages(hook):
    """mkdocs-jupyter leaves links of a notebook as written; a link to a sibling notebook becomes its page."""
    html = '<a href="tiled-detection.ipynb">t</a> <a href="decoding.ipynb#raw">d</a> <a href="https://x.org/a.ipynb">e</a>'
    out = hook.notebook_html_links(html, "0.19.0")
    assert 'href="../tiled-detection/"' in out and 'href="../decoding/#raw"' in out and 'href="https://x.org/a.ipynb"' in out


def test_main_url_of_a_file_outside_the_site_moves_to_the_release_tag(hook):
    base = "https://github.com/panyapat-wongdee/fastpipo/blob/main/"
    assert hook.site_link("README.md", base + "LICENSE", "0.19.0") == GH + "LICENSE"
    assert hook.site_link("README.md", base + "CITATION.cff", "0.19.0") == GH + "CITATION.cff"
    assert hook.site_link("README.md", base + "no/such/file.md", "0.19.0") == base + "no/such/file.md"


def test_notebook_links_to_repository_docs_become_site_pages(hook):
    base = "https://github.com/panyapat-wongdee/fastpipo/blob/main/"
    html = (f'<a href="{base}docs/guide/tiling.md">g</a> <a href="{base}docs/benchmarks.md#x">b</a> '
            f'<a href="{base}LICENSE">l</a>')
    out = hook.notebook_html_links(html, "0.19.0")
    assert 'href="../../guide/tiling/"' in out and 'href="../../benchmarks/#x"' in out
    assert f'href="{GH}LICENSE"' in out
