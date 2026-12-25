"""The benchmark input catalogue: fetch with license acceptance and checksums, derived inputs, DATA.md."""

import hashlib
import http.server
import io
import threading
import zipfile

import pytest

from benchmarks.harness import catalogue, data_md, derived, fetch, inputs, registry
from benchmarks.harness.catalogue import Recipe, Source


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _Server:
    def __init__(self, files):
        self.files = files
        self.hits = 0
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                outer.hits += 1
                body = outer.files.get(self.path)
                if body is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def url(self, name):
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/{name}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


PAYLOAD = b"toy dataset bytes" * 1000


@pytest.fixture
def server():
    srv = _Server({"/toy.bin": PAYLOAD})
    yield srv
    srv.close()


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTPIPO_BENCH_DATA", str(tmp_path / "cache"))
    return tmp_path / "cache"


def _toy(server, **over):
    fields = dict(id="toy", name="Toy dataset", version="1", kind="dataset", url=server.url("toy.bin"),
                  license="ToyLicense-1.0", license_url="https://example.org/license", citation="Toy et al.",
                  sha256=_sha(PAYLOAD), size_bytes=len(PAYLOAD), fetch="auto", terms="academic use only")
    fields.update(over)
    return Source(**fields)


def test_fetch_refuses_without_acceptance(server, cache, capsys):
    cat = {"toy": _toy(server)}
    with pytest.raises(SystemExit):
        fetch.fetch("toy", accept_license=False, interactive=False, catalogue=cat)
    out = capsys.readouterr().out
    assert "ToyLicense-1.0" in out and "academic use only" in out and "--accept-license" in out
    assert server.hits == 0
    assert not (cache / "toy").exists()


def test_fetch_interactive_yes(server, cache, monkeypatch):
    cat = {"toy": _toy(server)}
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    path = fetch.fetch("toy", accept_license=False, interactive=True, catalogue=cat)
    assert (path / "toy.bin").read_bytes() == PAYLOAD
    assert (cache / "toy" / ".ok").read_text().strip() == _sha(PAYLOAD)


def test_fetch_interactive_no(server, cache, monkeypatch):
    cat = {"toy": _toy(server)}
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    with pytest.raises(SystemExit):
        fetch.fetch("toy", accept_license=False, interactive=True, catalogue=cat)
    assert server.hits == 0


def test_fetch_checksum_mismatch(server, cache):
    wrong = "0" * 64
    cat = {"toy": _toy(server, sha256=wrong)}
    with pytest.raises(SystemExit) as err:
        fetch.fetch("toy", accept_license=True, interactive=False, catalogue=cat)
    assert wrong in str(err.value) and _sha(PAYLOAD) in str(err.value)
    left = [p.name for p in (cache / "toy").iterdir()] if (cache / "toy").exists() else []
    assert left == []


def test_fetch_partial_not_final(server, cache, monkeypatch):
    cat = {"toy": _toy(server)}
    real = fetch._iter_chunks

    def broken(response, size=1 << 16):
        it = real(response, 1000)
        yield next(it)
        raise RuntimeError("connection reset")

    monkeypatch.setattr(fetch, "_iter_chunks", broken)
    with pytest.raises(RuntimeError, match="reset"):
        fetch.fetch("toy", accept_license=True, interactive=False, catalogue=cat)
    assert [p.name for p in (cache / "toy").iterdir()] == []
    monkeypatch.setattr(fetch, "_iter_chunks", real)
    path = fetch.fetch("toy", accept_license=True, interactive=False, catalogue=cat)
    assert (path / "toy.bin").read_bytes() == PAYLOAD


def test_fetch_idempotent(server, cache):
    cat = {"toy": _toy(server)}
    fetch.fetch("toy", accept_license=True, interactive=False, catalogue=cat)
    hits = server.hits
    fetch.fetch("toy", accept_license=False, interactive=False, catalogue=cat)  # already there: no prompt, no download
    assert server.hits == hits


def test_fetch_unpacks_zip_and_rejects_traversal(cache):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("images/a.txt", "a")
    good = buf.getvalue()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.txt", "x")
    evil = buf.getvalue()
    srv = _Server({"/good.zip": good, "/evil.zip": evil})
    try:
        cat = {
            "good": _toy(srv, id="good", url=srv.url("good.zip"), sha256=_sha(good), unpack="zip"),
            "evil": _toy(srv, id="evil", url=srv.url("evil.zip"), sha256=_sha(evil), unpack="zip"),
        }
        path = fetch.fetch("good", accept_license=True, interactive=False, catalogue=cat)
        assert (path / "images" / "a.txt").read_text() == "a"
        assert not (path / "good.zip").exists()  # the archive is verified and unpacked, so it is not kept
        with pytest.raises(SystemExit, match="unsafe"):
            fetch.fetch("evil", accept_license=True, interactive=False, catalogue=cat)
        assert not (cache / "evil.txt").exists() and not (cache.parent / "evil.txt").exists()
        assert not (cache / "evil" / ".ok").exists()
    finally:
        srv.close()


def test_fetch_manual_prints_steps(server, cache, capsys):
    cat = {"hand": _toy(server, id="hand", fetch="manual", steps="Register at example.org, then unzip into DIR.")}
    with pytest.raises(fetch.ManualFetch) as err:
        fetch.fetch("hand", accept_license=True, interactive=False, catalogue=cat)
    assert "Register at example.org" in str(err.value)
    assert server.hits == 0


def test_fetch_manual_verifies_placed_file(server, cache):
    cat = {"hand": _toy(server, id="hand", fetch="manual", steps="Download it and put it in DIR.", filename="sub/toy.bin")}
    (cache / "hand" / "sub").mkdir(parents=True)
    (cache / "hand" / "sub" / "toy.bin").write_bytes(PAYLOAD)
    path = fetch.fetch("hand", accept_license=True, interactive=False, catalogue=cat)
    assert path == cache / "hand" and inputs.available("hand")
    assert server.hits == 0


def test_fetch_manual_rejects_wrong_placed_file(server, cache):
    cat = {"hand": _toy(server, id="hand", fetch="manual", steps="Download it and put it in DIR.", filename="toy.bin")}
    (cache / "hand").mkdir(parents=True)
    (cache / "hand" / "toy.bin").write_bytes(b"not the file")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        fetch.fetch("hand", accept_license=True, interactive=False, catalogue=cat)
    assert (cache / "hand" / "toy.bin").exists()  # the user's file is never deleted
    assert not inputs.available("hand")


def test_fetch_code_served_as_a_file_is_downloaded_not_cloned(server, cache):
    cat = {"wheel": _toy(server, id="wheel", kind="code", name="a wheel")}
    path = fetch.fetch("wheel", accept_license=True, interactive=False, catalogue=cat)
    assert (path / "toy.bin").read_bytes() == PAYLOAD  # a git clone would have failed on this URL


def test_fetch_unknown_id(cache):
    with pytest.raises(SystemExit, match="unknown"):
        fetch.fetch("nope", accept_license=True, interactive=False, catalogue={})


def test_inputs_available_follows_ok_marker(server, cache):
    assert not inputs.available("toy")
    fetch.fetch("toy", accept_license=True, interactive=False, catalogue={"toy": _toy(server)})
    assert inputs.available("toy")
    assert inputs.path("toy") == cache / "toy"


# ---------------------------------------------------------------- derived inputs

BUILDS = []


def toy_builder(ctx):
    BUILDS.append(ctx["device"])
    (ctx["out_dir"] / "built.txt").write_text(str(sorted(ctx["inputs"])))


def _derived_catalogue(server):
    base = _toy(server)
    der = Source(id="toy-derived", name="Derived toy", version="1", kind="derived", url="", license="same as toy",
                 license_url="", citation="", sha256="", size_bytes=0, fetch="auto",
                 recipe=Recipe(sources=("toy",), builder="test_bench_data:toy_builder", key_libs=("numpy",),
                               device=True, spec={"images": ["a", "b"]}))
    return {"toy": base, "toy-derived": der}


def test_derived_builds_and_caches(server, cache):
    cat = _derived_catalogue(server)
    fetch.fetch("toy", accept_license=True, interactive=False, catalogue=cat)
    BUILDS.clear()
    first = derived.resolve("toy-derived", catalogue=cat, device="cpu")
    again = derived.resolve("toy-derived", catalogue=cat, device="cpu")
    assert first == again and BUILDS == ["cpu"]
    assert (first / "built.txt").read_text() == "['toy']"
    assert first.parent.parent == cache / "derived"


def test_derived_key_changes_rebuild(server, cache, monkeypatch):
    cat = _derived_catalogue(server)
    fetch.fetch("toy", accept_license=True, interactive=False, catalogue=cat)
    BUILDS.clear()
    a = derived.resolve("toy-derived", catalogue=cat, device="cpu")
    monkeypatch.setattr(derived, "_lib_version", lambda name: "999.0")
    b = derived.resolve("toy-derived", catalogue=cat, device="cpu")
    c = derived.resolve("toy-derived", catalogue=cat, device="cuda:0")  # another device is another key
    assert len({a, b, c}) == 3 and a.exists() and BUILDS == ["cpu", "cpu", "cuda:0"]


def test_derived_needs_its_sources(server, cache):
    cat = _derived_catalogue(server)
    with pytest.raises(FileNotFoundError, match="toy"):
        derived.resolve("toy-derived", catalogue=cat, device="cpu")
    assert not derived.sources_available("toy-derived", cat)


# ---------------------------------------------------------------- DATA.md


def test_data_md_lists_sources_sorted_with_license_and_users(server):
    cat = {"b-toy": _toy(server, id="b-toy", name="B"), "a-toy": _toy(server, id="a-toy", name="A")}
    with registry.isolated():

        @registry.benchmark(name="toy.uses", level="kernel", needs=("cpu", "a-toy"))
        def uses(ctx):
            return []

        text = data_md.render(cat)
        assert data_md.render(cat) == text  # deterministic: no timestamps
    assert text.index("a-toy") < text.index("b-toy")
    assert "ToyLicense-1.0" in text and "toy.uses" in text and "academic use only" in text


def test_data_md_check(server, tmp_path):
    cat = {"toy": _toy(server)}
    path = tmp_path / "DATA.md"
    with registry.isolated():
        path.write_text(data_md.render(cat), encoding="utf-8")
        assert data_md.check(path, cat) is True
        cat2 = {"toy": _toy(server, license="Other-2.0")}
        assert data_md.check(path, cat2) is False


def test_real_catalogue_is_well_formed():
    """Every entry has what a reader needs to download and cite it (the catalogue grows with the ports)."""
    for source in catalogue.CATALOGUE.values():
        assert source.license and source.license_url, source.id
        assert source.fetch in ("auto", "manual"), source.id
        if source.kind == "derived":
            assert source.recipe is not None and all(s in catalogue.CATALOGUE for s in source.recipe.sources), source.id
        elif source.fetch == "auto":
            assert source.url.startswith("https://") and len(source.sha256) in (40, 64), source.id
        else:
            assert source.steps, source.id


# ---------------------------------------------------------------- builders


def test_mosaic_builder_stitches_row_major(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    from benchmarks.harness import builders

    root = tmp_path / "src"
    images = root / "VisDrone2019-DET-val" / "images"
    images.mkdir(parents=True)
    colors = {"a": (250, 0, 0), "b": (0, 250, 0), "c": (0, 0, 250), "d": (250, 250, 0)}
    for name, color in colors.items():
        Image.new("RGB", (8, 6), color).save(images / f"{name}.jpg", quality=100)
    out = tmp_path / "out"
    out.mkdir()
    spec = {"source": "visdrone-det-val", "rows": 2, "cols": 2, "images": list(colors), "out": "mosaic.jpg"}
    builders.mosaic({"inputs": {"visdrone-det-val": root}, "out_dir": out, "spec": spec, "device": "cpu"})
    mosaic = Image.open(out / "mosaic.jpg")
    assert mosaic.size == (16, 12)
    px = {(x, y): mosaic.getpixel((x, y)) for x, y in ((2, 2), (10, 2), (2, 9), (10, 9))}
    assert px[(2, 2)][0] > 200 and px[(10, 2)][1] > 200 and px[(2, 9)][2] > 200 and px[(10, 9)][0] > 200


def test_mosaic_builder_rejects_wrong_count_and_sizes(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    from benchmarks.harness import builders

    root = tmp_path / "src" / "images"
    root.mkdir(parents=True)
    Image.new("RGB", (8, 6)).save(root / "a.jpg")
    Image.new("RGB", (9, 6)).save(root / "b.jpg")
    out = tmp_path / "out"
    out.mkdir()
    base = {"inputs": {"visdrone-det-val": tmp_path / "src"}, "out_dir": out, "device": "cpu"}
    with pytest.raises(ValueError, match="needs 4 images"):
        builders.mosaic({**base, "spec": {"source": "visdrone-det-val", "rows": 2, "cols": 2, "images": ["a"], "out": "m.jpg"}})
    with pytest.raises(ValueError, match="same size"):
        builders.mosaic({**base, "spec": {"source": "visdrone-det-val", "rows": 1, "cols": 2, "images": ["a", "b"], "out": "m.jpg"}})
    with pytest.raises(FileNotFoundError, match="nope"):
        builders.mosaic({**base, "spec": {"source": "visdrone-det-val", "rows": 1, "cols": 1, "images": ["nope"], "out": "m.jpg"}})


def test_image_path_finds_dataset_images_and_mosaics(tmp_path):
    from benchmarks.harness import builders

    det = tmp_path / "det" / "VisDrone2019-DET-val" / "images"
    det.mkdir(parents=True)
    (det / "x_1.jpg").write_bytes(b"x")
    mosaic = tmp_path / "mosaic"
    mosaic.mkdir()
    (mosaic / "mosaic.jpg").write_bytes(b"m")
    inputs_ = {"visdrone-det-val": tmp_path / "det", "visdrone-mosaic-2x2": mosaic}
    assert builders.image_path(inputs_, {"source": "visdrone-det-val", "stem": "x_1"}) == det / "x_1.jpg"
    assert builders.image_path(inputs_, {"source": "visdrone-mosaic-2x2", "stem": "visdrone_mosaic_2x2"}) == mosaic / "mosaic.jpg"
    with pytest.raises(FileNotFoundError, match="nope"):
        builders.image_path(inputs_, {"source": "visdrone-det-val", "stem": "nope"})


def test_fetch_all_goes_on_after_one_checksum_mismatch(server, cache, capsys, monkeypatch):
    from benchmarks.harness import catalogue as cat_module

    cat = {"bad": _toy(server, id="bad", sha256="0" * 64), "good": _toy(server, id="good")}
    monkeypatch.setattr(cat_module, "CATALOGUE", cat)
    code = fetch.main([], all_sources=True, accept_license=True)
    out = capsys.readouterr().out
    assert code == 1 and "ok   good" in out and "checksum mismatch for bad" in out
    assert inputs.available("good") and not inputs.available("bad")


def test_fetch_all_goes_on_after_an_archive_that_cannot_be_unpacked(server, cache, capsys, monkeypatch):
    from benchmarks.harness import catalogue as cat_module

    cat = {"bad": _toy(server, id="bad", unpack="tar.gz"), "good": _toy(server, id="good")}  # the file is no archive
    monkeypatch.setattr(cat_module, "CATALOGUE", cat)
    assert fetch.main([], all_sources=True, accept_license=True) == 1
    out = capsys.readouterr().out
    assert "ok   good" in out and "FAIL bad: ReadError" in out
    assert inputs.available("good") and not inputs.available("bad")


def test_fetch_rejects_symlink_and_hardlink_members_of_a_tar(cache):
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        t.addfile(info)
    data = buf.getvalue()
    srv = _Server({"/x.tar.gz": data})
    try:
        cat = {"x": _toy(srv, id="x", url=srv.url("x.tar.gz"), sha256=_sha(data), unpack="tar.gz")}
        with pytest.raises(SystemExit, match="unsafe"):
            fetch.fetch("x", accept_license=True, interactive=False, catalogue=cat)
        assert not (cache / "x" / ".ok").exists() and not (cache / "x" / "link").exists()
    finally:
        srv.close()


def test_downloads_have_a_timeout(server, cache, monkeypatch):
    seen = {}
    real = fetch.urllib.request.urlopen

    def spy(url, *args, **kwargs):
        seen["timeout"] = kwargs.get("timeout")
        return real(url, *args, **kwargs)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", spy)
    fetch.fetch("toy", accept_license=True, interactive=False, catalogue={"toy": _toy(server)})
    assert seen["timeout"] and seen["timeout"] > 0


# ---------------------------------------------------------------- derived inputs: code, races, leftovers; stale files


def _module_builder_source(text):
    return f'def build(ctx):\n    (ctx["out_dir"] / "built.txt").write_text({text!r})\n'


def _toy_derived(builder, **recipe):
    return Source(id="toy-derived", name="Derived toy", version="1", kind="derived", url="", license="same", license_url="",
                  citation="", sha256="", size_bytes=0, fetch="auto",
                  recipe=Recipe(sources=(), builder=builder, **recipe))


def test_derived_key_follows_the_builder_code(tmp_path, cache, monkeypatch):
    import importlib
    import sys

    mod = tmp_path / "mods"
    mod.mkdir()
    (mod / "toybuild_mod.py").write_text(_module_builder_source("v1"))
    monkeypatch.syspath_prepend(str(mod))
    cat = {"toy-derived": _toy_derived("toybuild_mod:build")}
    first = derived.resolve("toy-derived", catalogue=cat, device="cpu")
    assert (first / "built.txt").read_text() == "v1"
    (mod / "toybuild_mod.py").write_text(_module_builder_source("version two"))
    importlib.invalidate_caches()
    sys.modules.pop("toybuild_mod", None)
    second = derived.resolve("toy-derived", catalogue=cat, device="cpu")
    assert second != first and (second / "built.txt").read_text() == "version two"
    assert (first / "built.txt").read_text() == "v1"  # the old build is left alone


RACE = {}


def racing_builder(ctx):
    """Another process finishes the same input while this one builds."""
    final = RACE["final"]
    final.mkdir(parents=True)
    (final / "winner.txt").write_text("won")
    (final / ".ok").write_text("ok\n")
    (ctx["out_dir"] / "mine.txt").write_text("mine")


def test_derived_concurrent_build_keeps_the_finished_one(cache):
    cat = {"toy-derived": _toy_derived("test_bench_data:racing_builder")}
    RACE["final"] = cache / "derived" / "toy-derived" / derived.key(cat["toy-derived"], cat, "cpu")
    path = derived.resolve("toy-derived", catalogue=cat, device="cpu")
    assert path == RACE["final"]
    assert (path / "winner.txt").read_text() == "won" and not (path / "mine.txt").exists()
    assert not [p for p in path.parent.iterdir() if p.name.startswith(".build-")]


def test_derived_stale_build_directories_are_cleaned_and_fresh_ones_kept(cache):
    import os
    import time

    cat = {"toy-derived": _toy_derived("test_bench_data:toy_builder")}
    parent = cache / "derived" / "toy-derived"
    (parent / ".build-dead").mkdir(parents=True)
    (parent / ".build-live").mkdir()
    old = time.time() - 3 * 86400
    os.utime(parent / ".build-dead", (old, old))
    derived.resolve("toy-derived", catalogue=cat, device="cpu")
    assert not (parent / ".build-dead").exists() and (parent / ".build-live").exists()


def test_fetch_clears_what_an_earlier_attempt_left(server, cache):
    (cache / "toy").mkdir(parents=True)
    (cache / "toy" / "old.txt").write_text("left over from a killed unpack")
    (cache / "toy" / "sub").mkdir()
    (cache / "toy" / "sub" / "x").write_text("x")
    path = fetch.fetch("toy", accept_license=True, interactive=False, catalogue={"toy": _toy(server)})
    assert sorted(p.name for p in path.iterdir() if p.name != ".ok") == ["toy.bin"]
