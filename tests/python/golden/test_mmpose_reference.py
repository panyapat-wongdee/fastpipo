"""mmpose_reference.load() leaves an installed torch alone."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

import mmpose_reference

GOLDEN = Path(__file__).resolve().parent


def test_load_does_not_remove_an_installed_torch():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("could not import 'torch': this check needs an installed torch")
    mmpose_reference._wheel_source()  # skips (as a missing reference) when the wheel is not configured
    code = (
        "import sys; sys.path.insert(0, %r); import mmpose_reference as m; m.load(); "
        "import torch; assert hasattr(torch, '__file__'); "
        "assert 'mmpose' not in sys.modules and 'mmpose.structures' not in sys.modules"
    ) % str(GOLDEN)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ))
    assert done.returncode == 0, done.stderr[-2000:]


def test_load_runs_without_torch_and_leaves_no_stub():
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("this check needs an environment without torch")
    mmpose_reference._wheel_source()
    code = (
        "import sys; sys.path.insert(0, %r); import mmpose_reference as m; mod = m.load(); "
        "assert callable(mod.oks_nms); assert 'torch' not in sys.modules"
    ) % str(GOLDEN)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ))
    assert done.returncode == 0, done.stderr[-2000:]
