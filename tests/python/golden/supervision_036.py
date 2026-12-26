"""A pytest plugin (``-p supervision_036``) that makes the installed supervision look like the announced 0.36.0.

supervision 0.33 and 0.34 name what 0.36.0 removes (``remove_in="0.36.0"`` in their source): old import paths and the
public array functions of ``detection.overlap.nms``. The plugin blocks those paths, deletes those functions, raises
for NaN confidences instead of warning, and reports version 0.36.0, before any test imports supervision. A test that
passes under it does not depend on anything announced for removal.
"""

from __future__ import annotations

import importlib.abc
import importlib.metadata
import importlib.util
import re
import sys
from pathlib import Path

VERSION = "0.36.0"
_REMOVED = re.compile(r'''remove_in["']?\s*[=:]\s*["']0\.36\.0["']''')


def removed_modules() -> set[str]:
    """The modules that are only a deprecated path to another module, by reading the source of supervision."""
    spec = importlib.util.find_spec("supervision")
    if spec is None or spec.origin is None:
        return set()
    root = Path(spec.origin).parent
    found = {"supervision.detection.utils.iou_and_nms"}  # announced in its warning, not with `remove_in`
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "\ndeprecated_module(" in text and _REMOVED.search(text):
            found.add(".".join(("supervision", *path.relative_to(root).with_suffix("").parts)))
    return found


class _Blocked(importlib.abc.MetaPathFinder):
    def __init__(self, names):
        self.names = names

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.names:
            raise ModuleNotFoundError(f"No module named {fullname!r} (removed in supervision {VERSION})", name=fullname)
        return None


def install() -> tuple[set[str], list[str]]:
    """Returns the blocked modules and the deleted functions."""
    modules = removed_modules()
    sys.meta_path.insert(0, _Blocked(modules))
    real = importlib.metadata.version
    importlib.metadata.version = lambda name: VERSION if name == "supervision" else real(name)

    import supervision
    from supervision.detection.overlap import nms

    names = [name for name in dir(nms) if not name.startswith("_") and hasattr(getattr(nms, name), "__deprecated__")]
    for name in names:
        for module in [m for key, m in list(sys.modules.items()) if key.split(".")[0] == "supervision"]:
            vars(module).pop(name, None)
    del supervision

    def refuse(scores):
        import numpy as np

        if np.isnan(np.asarray(scores, dtype=float)).any():
            raise ValueError("NaN confidence")

    nms._warn_on_nan_confidence = refuse
    return modules, names


BLOCKED, DELETED = install()
