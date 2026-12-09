"""Inputs built from other inputs (captured raw detections, mosaics): cached, keyed by their sources and tools."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as md
import importlib.util
import json
import os
import shutil
import time
import uuid
from pathlib import Path

from . import inputs
from . import catalogue as _catalogue
from .catalogue import Source


def _lib_version(name: str):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _device_id(device: str) -> str:
    """``cpu``, or the device string with the GPU's name (a capture on another GPU is another input)."""
    if not device.startswith("cuda"):
        return device
    try:
        import torch

        index = int(device.split(":")[1]) if ":" in device else 0
        return f"{device}:{torch.cuda.get_device_name(index)}"
    except Exception:  # noqa: BLE001
        return device


def sources_available(source_id: str, catalogue=None) -> bool:
    catalogue = _catalogue.CATALOGUE if catalogue is None else catalogue
    source = catalogue[source_id]
    return all(
        sources_available(s, catalogue) if catalogue[s].kind == "derived" else inputs.available(s)
        for s in source.recipe.sources
    )


def _builder_code_hash(builder: str) -> str:
    """sha256 of the source file of the module that holds the builder: a changed builder is another input."""
    module_name = builder.partition(":")[0]
    try:
        spec = importlib.util.find_spec(module_name)
        origin = spec.origin if spec is not None else None
        return hashlib.sha256(Path(origin).read_bytes()).hexdigest() if origin else ""
    except (ImportError, ValueError, OSError):
        return ""


def key(source: Source, catalogue=None, device: str = "cpu") -> str:
    """sha256 of what the build depends on: its sources' checksums, spec, builder (name and code), library versions,
    device."""
    catalogue = _catalogue.CATALOGUE if catalogue is None else catalogue
    recipe = source.recipe
    parts = []
    for sid in recipe.sources:
        dep = catalogue[sid]
        parts.append(key(dep, catalogue, device) if dep.kind == "derived" else dep.sha256)
    payload = {
        "sources": parts, "spec": recipe.spec, "builder": recipe.builder, "builder_code": _builder_code_hash(recipe.builder),
        "libs": {n: _lib_version(n) for n in recipe.key_libs},
        "device": _device_id(device) if recipe.device else None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:24]


def resolve(source_id: str, catalogue=None, device: str = "cpu") -> Path:
    """The directory of a derived input, building it first when this key has not been built."""
    catalogue = _catalogue.CATALOGUE if catalogue is None else catalogue
    source = catalogue[source_id]
    recipe = source.recipe
    if not sources_available(source_id, catalogue):
        missing = [s for s in recipe.sources if catalogue[s].kind != "derived" and not inputs.available(s)]
        raise FileNotFoundError(
            f"derived input {source_id!r} needs {', '.join(missing) or 'its sources'}; "
            f"run: python benchmarks/run.py fetch {' '.join(missing)} --accept-license"
        )
    final = inputs.cache_dir() / "derived" / source_id / key(source, catalogue, device)
    if (final / ".ok").is_file():
        return final
    module_name, _, func_name = recipe.builder.partition(":")
    builder = getattr(importlib.import_module(module_name), func_name)
    paths = {
        s: (resolve(s, catalogue, device) if catalogue[s].kind == "derived" else inputs.cache_dir() / s)
        for s in recipe.sources
    }
    final.parent.mkdir(parents=True, exist_ok=True)
    _clean_stale_builds(final.parent)
    work = final.parent / f".build-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    work.mkdir()
    try:
        builder({"inputs": paths, "out_dir": work, "spec": recipe.spec or {}, "device": device})
        (work / ".ok").write_text(final.name + "\n")
        if (final / ".ok").is_file():  # another process finished the same input first: keep its, readers may be using it
            return final
        if final.exists():  # a directory without the marker is never a finished input
            shutil.rmtree(final)
        work.rename(final)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return final


STALE_BUILD_SECONDS = 24 * 3600


def _clean_stale_builds(parent: Path) -> None:
    """Remove ``.build-*`` directories a killed process left (older than a day; a running build is much younger)."""
    now = time.time()
    for child in parent.glob(".build-*"):
        try:
            if now - child.stat().st_mtime > STALE_BUILD_SECONDS:
                shutil.rmtree(child, ignore_errors=True)
        except OSError:
            pass
