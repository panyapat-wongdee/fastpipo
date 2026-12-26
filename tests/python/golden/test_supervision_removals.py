"""The supervision adapter on an imitation of supervision 0.36.0: ``supervision_036.py`` removes from the installed
release what it announces for 0.36.0, and the adapter's golden tests run on what is left."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("supervision")

import versions  # noqa: E402

HERE = Path(__file__).parent
FILES = ("test_random_supervision.py", "test_adapter_supervision_soft_wbf.py", "test_adapter_supervision_obb_soft.py",
         "test_adapter_supervision_native_obb.py", "test_adapter_supervision_masks.py",
         "test_adapter_supervision_keypoints.py", "test_adapter_supervision_fusion.py")


@pytest.mark.skipif(not (0, 33) <= (versions.release("supervision") or (0,)) < (0, 36),
                    reason="the removals are announced by supervision 0.33 to 0.35")
def test_adapter_needs_nothing_that_supervision_0_36_removes():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    probe = ("import supervision_036 as s; assert len(s.BLOCKED) > 20 and len(s.DELETED) == 7, (s.BLOCKED, s.DELETED); "
             "import fastpipo.supervision as f; assert f._sv_compat.release() == (0, 36, 0)")
    subprocess.run([sys.executable, "-c", probe], env=env, check=True)
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "supervision_036", "-p", "no:cacheprovider", "-p", "no:xdist",
         *(str(HERE / name) for name in FILES)], env=env, capture_output=True, text=True, cwd=HERE.parents[2])
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-2000:]
