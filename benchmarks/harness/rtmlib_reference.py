"""Loads the rtmlib 0.0.16 pose modules from the pinned wheel, without installing rtmlib.

rtmlib requires `opencv-contrib-python`, which conflicts with the pinned `opencv-python`, and its package
`__init__` files import onnxruntime-based models. The helper builds empty package modules and executes only
the files the goldens need (`pre_processings`, `post_processings`, `rtmpose`, `rtmpose3d`, `vitpose`, `rtmo`, `base` and
`object_detection.post_processings`); `rtmlib.tools.file` (the checkpoint downloader) is a stub. The wheel is
Apache-2.0 and is read from `FASTPIPO_RTMLIB_WHEEL`, never copied into the repository.
"""

from __future__ import annotations

import hashlib
import os
import sys
import types
import zipfile
from pathlib import Path

WHEEL_SHA256 = "ba932b25f7d264d7ec4837545c5e7c392001f48b53e22e514cb1497882389eaa"
_PACKAGES = ("rtmlib", "rtmlib.tools", "rtmlib.tools.pose_estimation", "rtmlib.tools.object_detection")
_MODULES = {
    "rtmlib.tools.base": "rtmlib/tools/base.py",
    "rtmlib.tools.object_detection.post_processings": "rtmlib/tools/object_detection/post_processings.py",
    "rtmlib.tools.pose_estimation.pre_processings": "rtmlib/tools/pose_estimation/pre_processings.py",
    "rtmlib.tools.pose_estimation.post_processings": "rtmlib/tools/pose_estimation/post_processings.py",
    "rtmlib.tools.pose_estimation.rtmpose": "rtmlib/tools/pose_estimation/rtmpose.py",
    "rtmlib.tools.pose_estimation.rtmpose3d": "rtmlib/tools/pose_estimation/rtmpose3d.py",
    "rtmlib.tools.pose_estimation.vitpose": "rtmlib/tools/pose_estimation/vitpose.py",
    "rtmlib.tools.pose_estimation.rtmo": "rtmlib/tools/pose_estimation/rtmo.py",
}
_cached: types.SimpleNamespace | None = None


class ReferenceUnavailable(ImportError):
    """The rtmlib wheel or a module it needs is not there."""


def _wheel() -> Path:
    from . import inputs

    path = os.environ.get("FASTPIPO_RTMLIB_WHEEL", "")
    if not path:
        path = str(inputs.cache_dir() / "rtmlib-wheel" / "rtmlib-0.0.16-py3-none-any.whl")
    if not Path(path).is_file():
        raise ReferenceUnavailable(
            "set FASTPIPO_RTMLIB_WHEEL to the rtmlib 0.0.16 wheel, or run: python benchmarks/run.py fetch rtmlib-wheel --accept-license")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != WHEEL_SHA256:
        raise ReferenceUnavailable(f"the wheel at {path} is not rtmlib 0.0.16 (sha256 {digest})")
    return Path(path)


def load() -> types.SimpleNamespace:
    """Namespace with the modules `pre_processings`, `post_processings`, `rtmpose`, `vitpose`, `rtmo`, `od_post_processings`."""
    global _cached
    if _cached is not None:
        return _cached
    wheel = _wheel()
    try:
        import cv2  # noqa: F401
    except ImportError as exc:
        raise ReferenceUnavailable("could not import 'cv2': rtmlib needs it") from exc
    sources = {}
    with zipfile.ZipFile(wheel) as z:
        for name, member in _MODULES.items():
            sources[name] = z.read(member).decode("utf-8")
    touched = list(_PACKAGES) + list(_MODULES) + ["rtmlib.tools.file"]
    saved = {k: sys.modules.get(k) for k in touched}
    try:
        for name in _PACKAGES:
            pkg = types.ModuleType(name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = pkg
        stub = types.ModuleType("rtmlib.tools.file")
        stub.download_checkpoint = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no downloads in tests"))  # type: ignore[attr-defined]
        sys.modules["rtmlib.tools.file"] = stub
        loaded = {}
        # dependency order: base and the detection helpers first
        for name in _MODULES:
            module = types.ModuleType(name)
            module.__package__ = name.rpartition(".")[0]
            module.__file__ = _MODULES[name]
            sys.modules[name] = module
            exec(compile(sources[name], _MODULES[name], "exec"), module.__dict__)
            loaded[name] = module
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    _cached = types.SimpleNamespace(
        base=loaded["rtmlib.tools.base"],
        od_post_processings=loaded["rtmlib.tools.object_detection.post_processings"],
        pre_processings=loaded["rtmlib.tools.pose_estimation.pre_processings"],
        post_processings=loaded["rtmlib.tools.pose_estimation.post_processings"],
        rtmpose=loaded["rtmlib.tools.pose_estimation.rtmpose"],
        rtmpose3d=loaded["rtmlib.tools.pose_estimation.rtmpose3d"],
        vitpose=loaded["rtmlib.tools.pose_estimation.vitpose"],
        rtmo=loaded["rtmlib.tools.pose_estimation.rtmo"],
    )
    return _cached


def tool(cls, model_input_size, mean=None, std=None, **attributes):
    """An instance of an rtmlib tool class without a session (`object.__new__`): only `preprocess` / `postprocess` run.

    `model_input_size` is rtmlib's `(w, h)` (`(h, w)` for RTMO, which uses it as `(rows, columns)`).
    """
    obj = object.__new__(cls)
    obj.model_input_size = model_input_size
    obj.mean = mean
    obj.std = std
    for k, v in attributes.items():
        setattr(obj, k, v)
    return obj
