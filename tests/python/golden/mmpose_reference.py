"""Loads mmpose 1.3.2 `evaluation/functional/nms.py` from the pinned wheel, without installing mmpose.

mmpose's runtime pulls mmcv and mmengine, which the references do not need. The file imports `torch`
(only `nms_torch` uses it) and `mmpose.structures.bbox.bbox_overlaps` (only `nms_torch` uses it), so
both are stubbed when absent. The wheel is Apache-2.0 and is read from `FASTPIPO_MMPOSE_WHEEL`, never
copied into the repository.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

WHEEL_SHA256 = "70a77b4e5fc96a9295012ab0505b975f192b22372b2f59e3110200c1462576b6"
_MEMBER = "mmpose/evaluation/functional/nms.py"
_cached: types.ModuleType | None = None


def _skip(reason: str):
    pytest.skip(f"could not import 'mmpose': {reason}")


def _wheel_source(member: str = _MEMBER) -> str:
    path = os.environ.get("FASTPIPO_MMPOSE_WHEEL", "")
    if not path or not Path(path).is_file():
        _skip("set FASTPIPO_MMPOSE_WHEEL to the mmpose 1.3.2 wheel")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != WHEEL_SHA256:
        _skip(f"the wheel at FASTPIPO_MMPOSE_WHEEL is not mmpose 1.3.2 (sha256 {digest})")
    with zipfile.ZipFile(path) as z:
        return z.read(member).decode("utf-8")


def load() -> types.ModuleType:
    """The `nms.py` module of mmpose 1.3.2 (`oks_iou`, `oks_nms`, `soft_oks_nms`, `_rescore`)."""
    global _cached
    if _cached is not None:
        return _cached
    source = _wheel_source()
    names = ("mmpose", "mmpose.structures", "mmpose.structures.bbox")
    saved = {k: sys.modules.get(k) for k in names}
    stubbed_torch = False
    try:
        if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
            stub = types.ModuleType("torch")
            stub.Tensor = type("Tensor", (), {})  # type: ignore[attr-defined]
            sys.modules["torch"] = stub
            stubbed_torch = True
        bbox = types.ModuleType("mmpose.structures.bbox")
        bbox.bbox_overlaps = lambda *a, **k: None  # type: ignore[attr-defined]
        structures = types.ModuleType("mmpose.structures")
        structures.bbox = bbox  # type: ignore[attr-defined]
        package = types.ModuleType("mmpose")
        package.structures = structures  # type: ignore[attr-defined]
        sys.modules["mmpose"] = package
        sys.modules["mmpose.structures"] = structures
        sys.modules["mmpose.structures.bbox"] = bbox
        module = types.ModuleType("mmpose_reference_nms")
        # an installed torch is imported by the file itself and stays in sys.modules: removing it would make a
        # second import register torch's operators twice
        exec(compile(source, "mmpose/evaluation/functional/nms.py", "exec"), module.__dict__)
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
        if stubbed_torch:
            sys.modules.pop("torch", None)
    _cached = module
    return module


def to_kpts_db(kpts, scores, areas) -> list[dict]:
    """The `kpts_db` list mmpose takes, as `CocoMetric` builds it.

    `kpts` `(N, K, 2 or 3)`; a two-column array gets a zero third column, which mmpose reads as the joint
    score. `scores` and `areas` keep their dtype per item (NumPy scalars), the usual mix being float32
    keypoints with Python-float scores and areas.
    """
    kpts = np.asarray(kpts)
    if kpts.shape[2] == 2:
        kpts = np.concatenate([kpts, np.zeros(kpts.shape[:2] + (1,), kpts.dtype)], axis=2)
    return [{"keypoints": kpts[i], "score": scores[i], "area": areas[i]} for i in range(kpts.shape[0])]


def load_tta() -> types.ModuleType:
    """`mmpose/models/utils/tta.py` (`flip_heatmaps`, `flip_vectors`); it needs torch and nothing of mmpose."""
    pytest.importorskip("torch")
    module = types.ModuleType("mmpose_reference_tta")
    exec(compile(_wheel_source("mmpose/models/utils/tta.py"), "mmpose/models/utils/tta.py", "exec"), module.__dict__)
    return module
