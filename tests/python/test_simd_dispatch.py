"""The AVX2 dispatch switches and the status report of the native module."""

import os

import pytest

from fastpipo import _core

SWITCHES = {"pack_avx2": _core._pack_set_simd, "masks_avx2": _core._masks_set_simd}


def test_simd_info_reports_both_loops_as_bools():
    info = _core._simd_info()
    assert set(info) == {"pack_avx2", "masks_avx2"}
    assert all(isinstance(v, bool) for v in info.values())


@pytest.mark.parametrize("key", sorted(SWITCHES))
def test_switch_turns_the_loop_off_and_restores_it(key):
    before = _core._simd_info()[key]
    previous = SWITCHES[key](False)
    try:
        assert _core._simd_info()[key] is False
    finally:
        SWITCHES[key](previous)
    assert _core._simd_info()[key] is before


def test_avx2_matches_what_the_ci_expects():
    expected = os.environ.get("FASTPIPO_EXPECT_AVX2")
    if expected not in ("0", "1"):
        pytest.skip("FASTPIPO_EXPECT_AVX2 is not set")
    # "0": a platform without the x86 dispatch (macOS arm64) must report both loops off.
    want = expected == "1"
    assert _core._simd_info() == {"pack_avx2": want, "masks_avx2": want}
