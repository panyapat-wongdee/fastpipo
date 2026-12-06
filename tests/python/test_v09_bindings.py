"""Argument checks in the nanobind layer. Each case runs in a subprocess: before the checks existed a bad
argument crashed the interpreter, and a crash must fail one test instead of killing the run."""
import subprocess
import sys
import textwrap

import pytest

PRELUDE = """
import numpy as np
from fastpipo import _core
maps = np.random.default_rng(0).random((2, 4, 4), dtype=np.float32)
geo = (4, 4, 0, 0, 4, 4, 8, 8)  # mid_h, mid_w, top, left, win_h, win_w, out_h, out_w
"""


def run(body):
    code = PRELUDE + textwrap.dedent(body)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout + p.stderr


def expect_value_error(body, needle=None):
    code, out = run(
        "try:\n" + textwrap.indent(textwrap.dedent(body), "    ") + "\nexcept ValueError as e:\n    print('ValueError', e)\n"
    )
    assert code == 0, out
    assert "ValueError" in out, out
    if needle:
        assert needle in out, out


@pytest.mark.parametrize(
    "bounds",
    [
        "[[-1, 0, 4, 4], [0, 0, 8, 8]]",  # negative start
        "[[0, 0, 9, 8], [0, 0, 8, 8]]",  # end beyond the width
        "[[0, 0, 8, 9], [0, 0, 8, 8]]",  # end beyond the height
    ],
)
def test_decode_threshold_rejects_out_of_range_bounds(bounds):
    expect_value_error(
        f"""
        b = np.array({bounds}, dtype=np.int32)
        _core.decode_threshold(maps, *geo, 0.5, 0, 2, b)
        print('no error')
        """
    )


def test_decode_threshold_empty_range_is_allowed():
    # An inverted box gives start > end; that is an empty mask, not an error.
    code, out = run(
        """
        b = np.array([[5, 0, 2, 8], [0, 6, 8, 2]], dtype=np.int32)
        r = _core.decode_threshold(maps, *geo, 0.5, 0, 2, b)
        print('ok', int(r.sum()))
        """
    )
    assert code == 0 and "ok 0" in out, out


def test_oriented_result_rejects_wrong_width():
    expect_value_error(
        """
        rows = np.zeros((2, 9)); rows[:, 1] = 0.5; rows[:, 6:8] = 1.0
        corners = np.zeros((2, 4, 2)); radius = np.ones(2)
        s = _core.EbOrientedFusion(0, rows, corners, radius, False, False)
        s.step(0, 0.5)
        _core.EbOrientedFusion.result(s, 1000)
        print('no error')
        """,
        "width",
    )


def test_oriented_join_rejects_assigned_row():
    code, out = run(
        """
        rows = np.zeros((2, 12)); rows[:, 1] = 0.5
        corners = np.zeros((2, 4, 2))
        s = _core.EbOrientedFusion(1, rows, corners, None, False, False)
        s.step(0, 0.5)
        try:
            s.join_quad(0, 0)
            print('no error')
        except ValueError as e:
            print('ValueError', e)
        s.result(12)
        """
    )
    assert code == 0 and "ValueError" in out, out


def test_int32_overflow_is_value_error():
    expect_value_error("_core.decode_argmax(maps, 2**31, 4, 0, 0, 4, 4, 8, 8)", "mid_h")
