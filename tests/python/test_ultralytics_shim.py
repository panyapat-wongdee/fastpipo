"""The Ultralytics test shim: register / unregister with a stub ultralytics (no torch needed), and the package's lazy imports."""

import logging
import subprocess
import sys
import types

import pytest

from benchmarks.harness import ultralytics_shim as fpu  # noqa: E402


@pytest.fixture
def stub(monkeypatch):
    ops = types.ModuleType("ultralytics.utils.ops")
    ops.merge_tiles = lambda *a, **k: "reference"
    utils = types.ModuleType("ultralytics.utils")
    utils.ops = ops
    pkg = types.ModuleType("ultralytics")
    pkg.utils = utils
    pkg.__version__ = fpu.SUPPORTED_VERSIONS[0]
    for name, mod in (("ultralytics", pkg), ("ultralytics.utils", utils), ("ultralytics.utils.ops", ops)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(fpu, "_original", None)
    return pkg, ops


def test_register_replaces_and_unregister_restores(stub):
    _, ops = stub
    reference = ops.merge_tiles
    returned = fpu.register()
    assert returned is reference and ops.merge_tiles is fpu.merge_tiles_payloads
    fpu.unregister()
    assert ops.merge_tiles is reference


def test_register_twice_returns_the_same_original(stub):
    _, ops = stub
    reference = ops.merge_tiles
    assert fpu.register() is reference
    assert fpu.register() is reference and ops.merge_tiles is fpu.merge_tiles_payloads
    fpu.unregister(reference)
    assert ops.merge_tiles is reference


def test_unregister_without_register_is_a_no_op(stub):
    _, ops = stub
    reference = ops.merge_tiles
    fpu.unregister()
    assert ops.merge_tiles is reference


def test_other_versions_warn_but_register(stub, caplog):
    pkg, ops = stub
    pkg.__version__ = "9.0.0"
    with caplog.at_level(logging.WARNING, logger="fastpipo"):
        fpu.register()
    assert "9.0.0" in caplog.text and ops.merge_tiles is fpu.merge_tiles_payloads
    fpu.unregister()


@pytest.mark.parametrize("version", ["8.4.222", "8.4.231", "8.4.254", "8.4.259"])
def test_supported_version_does_not_warn(stub, caplog, version):
    stub[0].__version__ = version
    with caplog.at_level(logging.WARNING, logger="fastpipo"):
        fpu.register()
    assert caplog.text == ""
    fpu.unregister()


def test_importing_fastpipo_needs_neither_torch_nor_ultralytics():
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['ultralytics'] = None; "
        "import fastpipo; print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
