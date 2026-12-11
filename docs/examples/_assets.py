"""Inputs of the example notebooks: every image and weight file pinned by URL and sha256, downloaded once and cached.

Standard library only. A notebook calls ``fetch(name)`` for a local path and prints ``credit(name)`` next to any
output that shows the file. Nothing is downloaded at import time.

The cache is ``$FASTPIPO_EXAMPLES_CACHE``, else ``%LOCALAPPDATA%\\fastpipo-examples`` on Windows and
``~/.cache/fastpipo-examples`` elsewhere. A file whose checksum does not match is never left in the cache.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import sys
import tempfile
import time
import urllib.error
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


_COMMONS = "https://upload.wikimedia.org/wikipedia/commons"
_ULTRALYTICS = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
_AGPL = ("AGPL-3.0 weights of Ultralytics, downloaded from the Ultralytics assets release and run on your machine; "
         "FastPiPo does not redistribute them")

ASSETS: dict[str, Asset] = {
    # Images: Wikimedia Commons originals, license checked on each file page (10 Dec 2026).
    "shibuya": Asset(
        url=f"{_COMMONS}/2/2c/Shibuya_Crossing_%2851784580942%29.jpg",
        sha256="af2594b364ea8973f5cd6f15dd3c0dc2ca80d80e8ed80b826e3998e203d392c8",
        filename="shibuya-crossing-51784580942.jpg",
        license="CC BY 2.0, https://creativecommons.org/licenses/by/2.0",
        credit='"Shibuya Crossing" by Dick Thomas Johnson from Tokyo, Japan, '
               "https://commons.wikimedia.org/wiki/File:Shibuya_Crossing_(51784580942).jpg"),
    "marina": Asset(
        url=f"{_COMMONS}/d/d0/Aerial_view_of_a_marina_%28Unsplash%29.jpg",
        sha256="fe6f431a2e19b0461b83c8d9c544ac6b8a54f673b1d1803b2bb723cf21a738e9",
        filename="aerial-view-of-a-marina.jpg",
        license="CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/",
        credit='"Aerial view of a marina" by Enrapture Media (Unsplash), '
               "https://commons.wikimedia.org/wiki/File:Aerial_view_of_a_marina_(Unsplash).jpg"),
    "flea-market": Asset(
        url=f"{_COMMONS}/8/88/Flea_Market_in_Maracaibo.jpg",
        sha256="1c863f46c1a40eda9639160a4b5bf7e0a70f4f0f0248e921ad78330bced1698d",
        filename="flea-market-in-maracaibo.jpg",
        license="CC0 1.0, https://creativecommons.org/publicdomain/zero/1.0/",
        credit='"Flea Market in Maracaibo" by Wilfredo Rodríguez (Wilfredor), '
               "https://commons.wikimedia.org/wiki/File:Flea_Market_in_Maracaibo.jpg"),
    # Weights (AGPL-3.0, never committed).
    "yolo26n": Asset(url=f"{_ULTRALYTICS}/yolo26n.pt",
                     sha256="9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
                     filename="yolo26n.pt", license="AGPL-3.0", credit="Ultralytics YOLO26n (COCO)", note=_AGPL),
    "yolo26n-obb": Asset(url=f"{_ULTRALYTICS}/yolo26n-obb.pt",
                         sha256="6f51c78197aacda4a33be77294065a9001675fb893f56227a179731b53dbd2b0",
                         filename="yolo26n-obb.pt", license="AGPL-3.0", credit="Ultralytics YOLO26n-obb", note=_AGPL),
    "yolo26n-seg": Asset(url=f"{_ULTRALYTICS}/yolo26n-seg.pt",
                         sha256="361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f",
                         filename="yolo26n-seg.pt", license="AGPL-3.0", credit="Ultralytics YOLO26n-seg (COCO)",
                         note=_AGPL),
    "yolo26n-pose": Asset(url=f"{_ULTRALYTICS}/yolo26n-pose.pt",
                          sha256="eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9",
                          filename="yolo26n-pose.pt", license="AGPL-3.0", credit="Ultralytics YOLO26n-pose (COCO)",
                          note=_AGPL),
    # RTMPose-s (body7, 256x192), the "lightweight" pose model of rtmlib 0.0.16 (rtmlib/tools/solution/body.py).
    "rtmpose-s": Asset(
        url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
            "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        sha256="7673922e531014906ca4f0f239b7e233b740146a10b632deaa2a28d45470d802",
        filename="rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        license="Apache-2.0", credit="RTMPose-s (OpenMMLab mmpose, ONNX export)"),
}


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


# Wikimedia asks clients for a descriptive User-Agent with a contact, and answers 429 to anonymous bursts.
_USER_AGENT = "fastpipo-examples/0.19 (https://github.com/panyapat-wongdee/fastpipo)"


def _download(url: str, out, attempts: int = 4) -> None:
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                for block in iter(lambda: response.read(1 << 20), b""):
                    out.write(block)
            return
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt + 1 == attempts:
                raise
            out.seek(0)
            out.truncate()
            time.sleep(10 * (attempt + 1))


def fetch(name: str) -> Path:
    """The local path of asset ``name``: the cached file when its checksum matches, else a fresh download."""
    if name not in ASSETS:
        raise KeyError(f"no example asset named {name!r}; known: {', '.join(sorted(ASSETS)) or 'none'}")
    asset = ASSETS[name]
    directory = cache_dir()
    target = directory / asset.filename
    if target.is_file():
        if _sha256(target) == asset.sha256:
            return target
        target.unlink()  # a corrupt or outdated copy never stays behind, even if the download below fails
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{asset.filename}.", suffix=".part", dir=directory)
    tmp = Path(tmp_name)
    try:
        try:
            with os.fdopen(fd, "wb") as out:
                _download(asset.url, out)
        except (OSError, http.client.HTTPException) as exc:  # URLError and timeouts are OSError
            raise RuntimeError(f"example asset {name!r} ({asset.url}) could not be downloaded: {exc!r}") from exc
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
