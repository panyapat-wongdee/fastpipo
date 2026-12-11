"""mkdocs hooks: put the root Markdown files on the site unchanged and rewrite only their link targets.

The site is rendered from the same Markdown files a reader sees on GitHub. ``docs/`` is the site's ``docs_dir``;
the files of ``ROOT_FILES`` live outside it and are added as generated files read from their place in the
repository. A link is rewritten only in its target: a target in ``docs/`` or in ``ROOT_FILES`` becomes the relative
path between the two pages on the site, a file elsewhere in the repository becomes its GitHub URL at the release tag
``v{version}``. External URLs and anchors are unchanged, and so is text inside code.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/panyapat-wongdee/fastpipo"

ROOT_FILES: dict[str, str] = {
    "README.md": "index.md",
    "CHANGELOG.md": "changelog.md",
    "CONTRIBUTING.md": "contributing.md",
    "benchmarks/README.md": "benchmarks/suite.md",
    "benchmarks/DATA.md": "benchmarks/data.md",
}
_SITE_TO_REPO = {v: k for k, v in ROOT_FILES.items()}

_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")
_INLINE_CODE = re.compile(r"(`+)(.+?)\1", re.S)
_INLINE_LINK = re.compile(r"(!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\()(<[^>]*>|[^()\s]+(?:\([^()\s]*\)[^()\s]*)*)((?:\s+\"[^\"]*\")?\))")
_REF_DEF = re.compile(r"^( {0,3}\[[^\]]+\]:\s*)(\S+)(.*)$", re.M)
_HTML_ATTR = re.compile(r"(<(?:a|img)\b[^>]*?\s(?:href|src)=\")([^\"]+)(\")")


def project_version() -> str:
    """The version of ``[project]`` in pyproject.toml, read as text (the site build does not import fastpipo)."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^\[project\][^\[]*?^version = "([^"]+)"', text, re.M | re.S)
    if not m:
        raise ValueError("no version in the [project] table of pyproject.toml")
    return m.group(1)


def site_path(repo_path: str) -> str | None:
    """Where a repository file lives on the site, or None when the site does not hold it."""
    if repo_path in ROOT_FILES:
        return ROOT_FILES[repo_path]
    if repo_path.startswith("docs/"):
        return repo_path[len("docs/"):]
    return None


_MAIN_BLOB = f"{REPO_URL}/blob/main/"


def site_link(page_repo_path: str, target: str, version: str) -> str:
    """The target a link of ``page_repo_path`` gets on the site (see the module docstring). A GitHub URL of a file on
    ``main`` that the site holds (the README links that way, because it is also the PyPI page) becomes the site
    page; any other URL is unchanged."""
    if target.startswith(_MAIN_BLOB):
        path, sep, anchor = target[len(_MAIN_BLOB):].partition("#")
        page_site, target_site = site_path(page_repo_path), site_path(path)
        if page_site is not None and target_site is not None:
            return posixpath.relpath(target_site, posixpath.dirname(page_site) or ".") + sep + anchor
        if (ROOT / path).exists():  # a file the site does not hold: the released version of it
            return f"{REPO_URL}/blob/v{version}/{path}{sep}{anchor}"
        return target
    if not target or target.startswith("#") or _SCHEME.match(target) or target.startswith("//"):
        return target
    path, sep, anchor = target.partition("#")
    if not path:
        return target
    trailing = "/" if path.endswith("/") else ""
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(page_repo_path), path))
    if resolved.startswith("../") or resolved == "..":
        return target  # outside the repository: left for the strict build to report
    page_site = site_path(page_repo_path)
    target_site = site_path(resolved)
    if page_site is not None and target_site is not None:
        rel = posixpath.relpath(target_site, posixpath.dirname(page_site) or ".")
        return rel + trailing + sep + anchor
    if (ROOT / resolved).exists():
        return f"{REPO_URL}/blob/v{version}/{resolved}{trailing}{sep}{anchor}"
    return target  # a missing file: unchanged, so the strict build reports it


def _rewrite_prose(page_repo_path: str, text: str, version: str) -> str:
    # Inline code is set aside first (a link's text may hold code; code may hold link-like text), then restored.
    codes: list[str] = []

    def hide(m):
        codes.append(m.group(0))
        return f"\x00{len(codes) - 1}\x00"

    text = _INLINE_CODE.sub(hide, text)
    text = _INLINE_LINK.sub(lambda m: m.group(1) + _target(page_repo_path, m.group(2), version) + m.group(3), text)
    text = _REF_DEF.sub(lambda m: m.group(1) + site_link(page_repo_path, m.group(2), version) + m.group(3), text)
    text = _HTML_ATTR.sub(lambda m: m.group(1) + site_link(page_repo_path, m.group(2), version) + m.group(3), text)
    return re.sub("\x00(\\d+)\x00", lambda m: codes[int(m.group(1))], text)


def _target(page_repo_path: str, raw: str, version: str) -> str:
    if raw.startswith("<") and raw.endswith(">"):
        return "<" + site_link(page_repo_path, raw[1:-1], version) + ">"
    return site_link(page_repo_path, raw, version)


def rewrite_links(page_repo_path: str, markdown: str, version: str) -> str:
    """``markdown`` with every link target outside code passed through ``site_link``."""
    lines = markdown.splitlines(keepends=True)
    out, prose, fence = [], [], None
    for line in lines:
        m = _FENCE.match(line)
        if fence is None and m:
            out.append(_rewrite_prose(page_repo_path, "".join(prose), version))
            prose = []
            fence = m.group(1)
            out.append(line)
        elif fence is not None:
            out.append(line)
            if line.lstrip().startswith(fence):
                fence = None
        else:
            prose.append(line)
    out.append(_rewrite_prose(page_repo_path, "".join(prose), version))
    return "".join(out)


def repo_path_of(src_uri: str) -> str:
    """The repository path of a site page (its ``File.src_uri``)."""
    return _SITE_TO_REPO.get(src_uri, f"docs/{src_uri}")


# --- mkdocs events -----------------------------------------------------------------------------------------------

def on_files(files, config):
    from mkdocs.structure.files import File

    for repo_path, site in ROOT_FILES.items():
        existing = files.get_file_from_path(site)
        if existing is not None:
            files.remove(existing)
        files.append(File.generated(config, site, abs_src_path=str(ROOT / repo_path)))
    return files


def on_page_markdown(markdown, page, config, files):
    return rewrite_links(repo_path_of(page.file.src_uri), markdown, project_version())


_NB_LINK = re.compile(r'href="([A-Za-z0-9_.-]+)\.ipynb(#[^"]*)?"')
_NB_REPO_LINK = re.compile(r'href="' + re.escape(_MAIN_BLOB) + r'([^"#]+)(#[^"]*)?"')


def notebook_html_links(html: str, version: str) -> str:
    """Links of a notebook page (mkdocs-jupyter leaves them as written). A sibling notebook (``x.ipynb``) becomes its
    page (``../x/``); a GitHub URL of ``main`` becomes the site page of a file under ``docs/`` (the page lives at
    ``examples/<name>/``), or the file at the release tag."""
    html = _NB_LINK.sub(lambda m: f'href="../{m.group(1)}/{m.group(2) or ""}"', html)

    def repo(m):
        path, anchor = m.group(1), m.group(2) or ""
        if path.startswith("docs/") and path.endswith(".md"):
            page = path[len("docs/"):-len(".md")]
            page = page[: -len("index")] if page.endswith("index") else page + "/"
            return f'href="../../{page}{anchor}"'
        if (ROOT / path).exists():
            return f'href="{REPO_URL}/blob/v{version}/{path}{anchor}"'
        return m.group(0)

    return _NB_REPO_LINK.sub(repo, html)


def on_page_content(html, page, config, files):
    if page.file.src_uri.endswith(".ipynb"):
        return notebook_html_links(html, project_version())
    return html
