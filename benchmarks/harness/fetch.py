"""Download a catalogue input into the cache, with license acceptance, a checksum and no partial files."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import uuid
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from . import inputs
from . import catalogue as _catalogue
from .catalogue import Source


class ManualFetch(Exception):
    """The input has no stable public URL; the message says what to do by hand."""


def _iter_chunks(response, size=1 << 20):
    while True:
        chunk = response.read(size)
        if not chunk:
            return
        yield chunk


def _announce(source: Source) -> None:
    print(f"{source.name} {source.version} ({source.id})")
    print(f"  source:  {source.url}")
    print(f"  license: {source.license} ({source.license_url})")
    if source.terms:
        print(f"  terms:   {source.terms}")
    if source.size_bytes:
        print(f"  size:    {source.size_bytes / 1e6:,.1f} MB")


def _accepted(source: Source, accept_license: bool, interactive: bool) -> bool:
    _announce(source)
    if accept_license:
        return True
    if interactive:
        return input("Accept this license and download? [y/N] ").strip().lower() in ("y", "yes")
    print("  not downloaded: pass --accept-license to accept the license above")
    return False


def _safe_members(names, dest: Path):
    root = dest.resolve()
    for name in names:
        target = (dest / name).resolve()
        if target != root and root not in target.parents:
            raise SystemExit(f"unsafe path in archive: {name!r}")


def _unpack(archive: Path, kind: str, dest: Path) -> None:
    if kind == "zip":
        with zipfile.ZipFile(archive) as z:
            _safe_members(z.namelist(), dest)
            z.extractall(dest)
    elif kind == "tar.gz":
        with tarfile.open(archive) as t:
            _safe_members(t.getnames(), dest)
            for member in t.getmembers():
                if member.issym() or member.islnk() or member.isdev():
                    raise SystemExit(f"unsafe member in archive: {member.name!r}")
            t.extractall(dest)
    else:
        raise ValueError(f"unknown archive kind {kind!r}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in _iter_chunks(f):
            digest.update(chunk)
    return digest.hexdigest()


def _mismatch(source: Source, actual: str) -> SystemExit:
    return SystemExit(
        f"checksum mismatch for {source.id}: expected {source.sha256}, got {actual}. "
        f"The source file changed or the download is corrupt; nothing was kept."
    )


def _download(source: Source, dest_dir: Path) -> Path:
    name = source.filename or Path(urlparse(source.url).path).name or source.id
    final = dest_dir / name
    part = dest_dir / f".part-{uuid.uuid4().hex[:8]}"
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(source.url, timeout=60) as response, open(part, "wb") as f:  # noqa: S310
            for chunk in _iter_chunks(response):
                digest.update(chunk)
                f.write(chunk)
        actual = digest.hexdigest()
        if actual != source.sha256:
            raise _mismatch(source, actual)
        os.replace(part, final)
    finally:
        if part.exists():
            part.unlink()
    return final


def _clone(source: Source, dest_dir: Path) -> None:
    target = dest_dir / "repo"
    subprocess.run(["git", "clone", "--quiet", source.url, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--quiet", source.version], check=True)
    head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    if head != source.sha256:
        shutil.rmtree(target, ignore_errors=True)
        raise SystemExit(f"{source.id}: {source.version} is commit {head}, the catalogue expects {source.sha256}")


def fetch(source_id: str, *, accept_license: bool, interactive: bool, catalogue=None) -> Path:
    """Fetch ``source_id`` into the cache and return its directory.

    A fetched input is left alone. Otherwise the license is shown and must be accepted (``accept_license`` or an
    interactive yes), the file is downloaded to a ``.part-*`` name, checked against the catalogue's sha256 and only
    then moved into place, unpacked when the entry says so, and marked with ``.ok``.
    """
    catalogue = _catalogue.CATALOGUE if catalogue is None else catalogue
    if source_id not in catalogue:
        raise SystemExit(f"unknown input {source_id!r}; known: {', '.join(sorted(catalogue)) or '(none)'}")
    source = catalogue[source_id]
    if source.kind == "derived":
        raise SystemExit(f"{source_id} is built from other inputs by `run`, not downloaded")
    dest = inputs.cache_dir() / source_id
    marker = dest / ".ok"
    if marker.is_file() and marker.read_text().strip() == source.sha256:
        return dest
    if source.fetch == "manual":
        placed = dest / source.filename if source.filename else None
        if placed is not None and placed.is_file():
            actual = _sha256_file(placed)
            if actual != source.sha256:
                raise SystemExit(
                    f"checksum mismatch for {source.id}: expected {source.sha256}, got {actual}. "
                    f"{placed} is not the file the catalogue names; it was left in place."
                )
            if source.unpack:
                _unpack(placed, source.unpack, dest)
            marker.write_text(source.sha256 + "\n")
            return dest
        _announce(source)
        where = f" Put the file at {dest / source.filename}, then run `python benchmarks/run.py fetch {source_id}`." \
            if source.filename else ""
        raise ManualFetch(f"{source_id} is fetched by hand: {source.steps}{where}")
    if not _accepted(source, accept_license, interactive):
        raise SystemExit(1)
    dest.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    for child in dest.iterdir():  # what an earlier killed attempt left (a half-unpacked tree, a .part file)
        shutil.rmtree(child, ignore_errors=True) if child.is_dir() and not child.is_symlink() else child.unlink(missing_ok=True)
    try:
        if source.kind == "code" and source.url.endswith(".git"):
            _clone(source, dest)
        else:
            downloaded = _download(source, dest)
            if source.unpack:
                _unpack(downloaded, source.unpack, dest)
                downloaded.unlink()  # verified and unpacked: keep one copy on disk
    except BaseException:
        # nothing half-made stays: an unpacked or cloned tree without .ok is never used, and the next fetch starts clean
        for child in dest.iterdir():
            shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
        raise
    marker.write_text(source.sha256 + "\n")
    return dest


def main(ids, *, all_sources: bool, accept_license: bool) -> int:
    cat = _catalogue.CATALOGUE
    interactive = sys.stdin is not None and sys.stdin.isatty()
    wanted = sorted(i for i, s in cat.items() if s.kind != "derived") if all_sources else list(ids)
    if not wanted:
        raise SystemExit("name at least one input id, or use --all")
    code = 0
    for source_id in wanted:
        try:
            path = fetch(source_id, accept_license=accept_license, interactive=interactive)
            print(f"ok   {source_id}: {path}")
        except ManualFetch as exc:
            print(f"hand {exc}")
            code = code or (0 if all_sources else 1)
        except SystemExit as exc:
            if all_sources:  # one input failing (license refused, checksum mismatch) does not stop the others
                if isinstance(exc.code, str):
                    print(f"FAIL {exc.code}")
                code = 1
                continue
            raise
        except Exception as exc:  # noqa: BLE001 - a lost connection or a broken archive, for example
            if not all_sources:
                raise
            print(f"FAIL {source_id}: {type(exc).__name__}: {exc}")
            code = 1
    return code
