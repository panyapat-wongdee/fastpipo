"""The notebook asset helper (docs/examples/_assets.py): pinned downloads, verified, cached, never half-written."""

import hashlib
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# These tests check repository files (tools/, docs/, README.md), not the installed package. A cibuildwheel test run
# copies only tests/ and benchmarks/ next to the wheel, so they skip there; the `test` jobs run them on the checkout.
pytestmark = pytest.mark.skipif(not (ROOT / "docs" / "examples" / "_assets.py").is_file(), reason="needs the repository checkout")


@pytest.fixture
def assets(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("_assets", ROOT / "docs" / "examples" / "_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("FASTPIPO_EXAMPLES_CACHE", str(tmp_path / "cache"))
    return module


def _local(assets, tmp_path, monkeypatch, payload=b"pixels", sha=None):
    src = tmp_path / "upstream.bin"
    src.write_bytes(payload)
    entry = assets.Asset(url=src.as_uri(), sha256=sha or hashlib.sha256(payload).hexdigest(), filename="img.jpg",
                         license="CC BY 2.0", credit="Photo by someone", note="")
    monkeypatch.setitem(assets.ASSETS, "toy", entry)
    return entry


def test_fetch_downloads_and_verifies(assets, tmp_path, monkeypatch):
    _local(assets, tmp_path, monkeypatch)
    path = assets.fetch("toy")
    assert path == assets.cache_dir() / "img.jpg" and path.read_bytes() == b"pixels"


def test_fetch_uses_cache(assets, tmp_path, monkeypatch):
    _local(assets, tmp_path, monkeypatch)
    first = assets.fetch("toy")

    def no_network(*a, **k):
        raise AssertionError("downloaded again")

    monkeypatch.setattr(assets.urllib.request, "urlopen", no_network)
    assert assets.fetch("toy") == first


def test_fetch_replaces_a_corrupt_cached_file(assets, tmp_path, monkeypatch):
    _local(assets, tmp_path, monkeypatch)
    assets.cache_dir().mkdir(parents=True)
    (assets.cache_dir() / "img.jpg").write_bytes(b"truncated")
    assert assets.fetch("toy").read_bytes() == b"pixels"


def test_fetch_bad_checksum_leaves_nothing(assets, tmp_path, monkeypatch):
    _local(assets, tmp_path, monkeypatch, sha="0" * 64)
    with pytest.raises(RuntimeError, match="toy") as info:
        assets.fetch("toy")
    assert "0" * 64 in str(info.value) and hashlib.sha256(b"pixels").hexdigest() in str(info.value)
    assert list(assets.cache_dir().iterdir()) == []


def test_fetch_unknown_name(assets):
    with pytest.raises(KeyError, match="nope"):
        assets.fetch("nope")


def test_credit_line(assets, tmp_path, monkeypatch):
    _local(assets, tmp_path, monkeypatch)
    line = assets.credit("toy")
    assert "Photo by someone" in line and "CC BY 2.0" in line


def test_cache_dir_default(assets, monkeypatch):
    monkeypatch.delenv("FASTPIPO_EXAMPLES_CACHE")
    assert assets.cache_dir().name == "fastpipo-examples"


def test_assets_table_complete(assets):
    for name, a in assets.ASSETS.items():
        assert a.url.startswith(("https://", "http://images.cocodataset.org/")), name
        assert re.fullmatch(r"[0-9a-f]{64}", a.sha256), name
        assert a.license.strip() and a.credit.strip(), name
        assert a.filename and "/" not in a.filename and "\\" not in a.filename, name
    assert len({a.filename for a in assets.ASSETS.values()}) == len(assets.ASSETS)


def test_a_cut_download_names_the_asset_and_leaves_nothing(assets, tmp_path, monkeypatch):
    import http.client

    _local(assets, tmp_path, monkeypatch)

    def cut(url, out, attempts=4):
        out.write(b"pix")
        raise http.client.IncompleteRead(b"pix", 3)

    monkeypatch.setattr(assets, "_download", cut)
    with pytest.raises(RuntimeError, match="toy"):
        assets.fetch("toy")
    assert list(assets.cache_dir().iterdir()) == []


def test_a_corrupt_cached_file_is_removed_even_when_the_download_fails(assets, tmp_path, monkeypatch):
    import urllib.error

    _local(assets, tmp_path, monkeypatch)
    assets.cache_dir().mkdir(parents=True)
    (assets.cache_dir() / "img.jpg").write_bytes(b"truncated")

    def offline(url, out, attempts=4):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(assets, "_download", offline)
    with pytest.raises(RuntimeError, match="toy"):
        assets.fetch("toy")
    assert list(assets.cache_dir().iterdir()) == []
