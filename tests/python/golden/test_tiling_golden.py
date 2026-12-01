"""tile_grid and crop_tiles against SAHI 0.14.1 and supervision 0.32.3 (exact equality)."""

import math

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

pytest.importorskip("sahi")

import fastpipo as fpp  # noqa: E402
from fastpipo import _tiling  # noqa: E402
from sahi.slicing import get_slice_bboxes  # noqa: E402

pytest.importorskip("supervision")
from supervision.detection.tools.inference_slicer import InferenceSlicer  # noqa: E402

MAX_TILES = 10_000

_ratio = st.one_of(st.integers(0, 95).map(lambda i: i / 100), st.just(0.2))


def _tile_count_ok(h, w, th, tw, oh, ow):
    return math.ceil(h / max(1, th - oh)) * math.ceil(w / max(1, tw - ow)) <= MAX_TILES


@settings(deadline=None)
@given(
    h=st.integers(1, 10_000),
    w=st.integers(1, 10_000),
    th=st.integers(16, 4096),
    tw=st.integers(16, 4096),
    rh=_ratio,
    rw=_ratio,
)
def test_sahi_layout_matches(h, w, th, tw, rh, rw):
    assume(_tile_count_ok(h, w, th, tw, int(rh * th), int(rw * tw)))
    got = fpp.tile_grid((h, w), (th, tw), overlap_ratio=(rh, rw)).xyxy.tolist()
    assert got == get_slice_bboxes(h, w, th, tw, True, rh, rw)


def _auto_sweep():
    for n in range(14, 29):
        for count in (2**n - 1, 2**n, 2**n + 1):
            for num, den in ((1, 1), (2, 1), (1, 2)):
                # H * W near count with H : W = num : den
                h = max(1, round(math.sqrt(count * num / den)))
                w = max(1, round(count / h))
                yield h, w


def test_sahi_auto_matches():
    for h, w in _auto_sweep():
        got = fpp.tile_grid((h, w)).xyxy.tolist()
        assert got == get_slice_bboxes(h, w, None, None, True), (h, w)


def test_sahi_auto_branches():
    labels = set()
    factors = set()
    for h, w in _auto_sweep():
        labels.add(_tiling._sahi_auto_params(h, w)[4])
        factors.add((h * w - 1).bit_length() - 1)
    assert labels == {"low", "medium", "high", "ultra-high"}
    assert 18 in factors and 21 in factors


@settings(deadline=None)
@given(
    h=st.integers(1, 10_000),
    w=st.integers(1, 10_000),
    th=st.integers(16, 4096),
    tw=st.integers(16, 4096),
    data=st.data(),
)
def test_supervision_layout_matches(h, w, th, tw, data):
    oh = data.draw(st.integers(0, th - 1))
    ow = data.draw(st.integers(0, tw - 1))
    assume(_tile_count_ok(h, w, th, tw, oh, ow))
    got = fpp.tile_grid((h, w), (th, tw), overlap_px=(oh, ow), semantics="supervision").xyxy.tolist()
    assert got == InferenceSlicer._generate_offset((w, h), (tw, th), (ow, oh)).tolist()
