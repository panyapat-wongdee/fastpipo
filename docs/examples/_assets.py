"""Inputs of the example notebooks: every image and weight file pinned by URL and sha256, downloaded once and cached.

Standard library only. A notebook calls ``fetch(name)`` for a local path and prints ``credit(name)`` next to any
output that shows the file. Nothing is downloaded at import time.

The cache is ``$FASTPIPO_EXAMPLES_CACHE``, else ``%LOCALAPPDATA%\\fastpipo-examples`` on Windows and
``~/.cache/fastpipo-examples`` elsewhere. A file whose checksum does not match is never left in the cache.
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import NamedTuple


class Asset(NamedTuple):
    url: str
    sha256: str
    filename: str
    license: str
    credit: str
    note: str = ""


ASSETS: dict[str, Asset] = {}


def cache_dir() -> Path:
    env = os.environ.get("FASTPIPO_EXAMPLES_CACHE")
    if env:
        return Path(env)
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "fastpipo-examples"
    return Path.home() / ".cache" / "fastpipo-examples"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str) -> Path:
    """The local path of asset ``name``: the cached file when its checksum matches, else a fresh download."""
    if name not in ASSETS:
        raise KeyError(f"no example asset named {name!r}; known: {', '.join(sorted(ASSETS)) or 'none'}")
    asset = ASSETS[name]
    directory = cache_dir()
    target = directory / asset.filename
    if target.is_file() and _sha256(target) == asset.sha256:
        return target
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{asset.filename}.", suffix=".part", dir=directory)
    tmp = Path(tmp_name)
    try:
        request = urllib.request.Request(asset.url, headers={"User-Agent": "fastpipo-examples"})
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=120) as response:
            for block in iter(lambda: response.read(1 << 20), b""):
                out.write(block)
        actual = _sha256(tmp)
        if actual != asset.sha256:
            raise RuntimeError(f"example asset {name!r} ({asset.url}) has sha256 {actual}, expected {asset.sha256}; "
                               "the upstream file changed or the download was cut")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def credit(name: str) -> str:
    """One line naming the source, the author and the license of asset ``name``."""
    asset = ASSETS[name]
    text = f"{asset.filename}: {asset.credit} ({asset.license})"
    return text + (f". {asset.note}" if asset.note else "")
