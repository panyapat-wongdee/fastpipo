"""v0.20: the entry points whose fixed cost per call was cut keep every input rule.

float64, strided, list and integer input give the result of float32 C-contiguous input (or of the same values in their
own dtype); NaN raises ValueError; bool arrays raise TypeError; ``(0,)`` is N = 0; a copy is logged at DEBUG.
"""

import logging

import numpy as np
import pytest

import fastpipo as fpp


def _data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.integers(0, 300, (n, 2))
    wh = rng.integers(5, 60, (n, 2))
    boxes = np.concatenate([xy, xy + wh], axis=1).astype(np.float32)
    scores = rng.permutation(np.linspace(0.2, 0.95, n)).astype(np.float32)
    return boxes, scores, rng.integers(0, 3, n)


def _native(name):
    fn = getattr(fpp, name)
    return lambda b, s, c=None, **kw: fn(b, s, c, threshold=0.4, **kw)


def _sahi(name):
    fn = getattr(fpp.sahi, name)

    def call(b, s, c=None, **kw):
        cls = np.zeros(len(s)) if c is None else np.asarray(c, np.float64)
        arr = np.concatenate([np.asarray(b, np.float64).reshape(-1, 4), np.asarray(s, np.float64)[:, None],
                              cls[:, None]], axis=1)
        return fn(arr.astype(np.asarray(b).dtype if np.asarray(b).dtype.kind == "f" else np.float32), threshold=0.4)

    return call


NATIVE = ["nms", "greedy_nmm", "nmm"]
SAHI = ["nms", "greedy_nmm", "nmm"]


def _same(a, b):
    if isinstance(a, np.ndarray):
        assert np.array_equal(a, b) and a.dtype == b.dtype
        return
    for f in ("boxes", "scores", "keep"):
        x, y = getattr(a, f), getattr(b, f)
        assert np.array_equal(x, y), f
    assert (a.class_ids is None) == (b.class_ids is None)
    if a.class_ids is not None:
        assert np.array_equal(a.class_ids, b.class_ids)
    for f in ("indptr", "indices", "merged"):
        assert np.array_equal(getattr(a.groups, f), getattr(b.groups, f)), f


@pytest.mark.parametrize("name", NATIVE)
def test_native_layouts_and_dtypes(name):
    fn = _native(name)
    b, s, c = _data()
    ref = fn(b, s, c)
    strided = np.zeros((len(b), 8), np.float32)
    strided[:, ::2] = b
    _same(fn(strided[:, ::2], s, c), ref)
    _same(fn(b.tolist(), s.tolist(), c.tolist()), ref)
    _same(fn(b.astype(np.int64), s, c), fn(b.astype(np.float32), s, c))
    _same(fn(b, s, c.astype(np.float64)), ref)
    _same(fn(b, s, c.astype(np.int32)), ref)
    r64 = fn(b.astype(np.float64), s.astype(np.float64), c)
    assert r64.boxes.dtype == np.float64
    r_none = fn(b, s)
    assert r_none.class_ids is None


@pytest.mark.parametrize("name", NATIVE)
def test_native_rejects(name):
    fn = _native(name)
    b, s, c = _data()
    bad = b.copy()
    bad[7, 2] = np.nan
    with pytest.raises(ValueError, match="NaN or inf"):
        fn(bad, s, c)
    bad_s = s.copy()
    bad_s[3] = np.inf
    with pytest.raises(ValueError, match="NaN or inf"):
        fn(b, bad_s, c)
    with pytest.raises(TypeError):
        fn(b > 10, s, c)
    with pytest.raises(TypeError):
        fn(b, s > 0.5, c)
    with pytest.raises(ValueError, match="integer-valued"):
        fn(b, s, c + 0.5)
    nan_c = c.astype(np.float64)
    nan_c[0] = np.nan
    with pytest.raises(ValueError, match="integer-valued"):
        fn(b, s, nan_c)
    inf_c = c.astype(np.float64)
    inf_c[0] = np.inf
    with pytest.raises(ValueError, match="integer-valued"):
        fn(b, s, inf_c)
    with pytest.raises(ValueError, match="fit in int64"):
        fn(b, s, np.full(len(s), 2.0**63))
    with pytest.raises(ValueError, match="length"):
        fn(b, s[:-1], c)
    with pytest.raises(TypeError):
        _native(name)(b, s, c, class_agnostic=1)


@pytest.mark.parametrize("name", NATIVE)
def test_native_empty(name):
    fn = _native(name)
    for empty in ([], np.zeros(0), np.zeros((0, 4), np.float32)):
        r = fn(empty, [], None)
        assert r.boxes.shape == (0, 4) and r.keep.shape == (0,) and r.groups.indptr.tolist() == [0]


@pytest.mark.parametrize("name", NATIVE)
def test_native_copy_is_logged(name, caplog):
    fn = _native(name)
    b, s, c = _data()
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        fn(np.asfortranarray(b), s, c)
    assert any("non-contiguous" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        fn(b.astype(np.int32), s, c)
    assert any("converting dtype" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        fn(b, s, c)
    assert not any("boxes" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("name", SAHI)
def test_sahi_arrays(name):
    fn = _sahi(name)
    b, s, c = _data()
    ref = fn(b, s, c)
    again = fn(b.astype(np.float64), s.astype(np.float64), c)
    if isinstance(ref, np.ndarray):
        assert np.array_equal(ref, again)
    else:
        assert np.array_equal(ref.keep, again.keep)
    bad = b.copy()
    bad[2, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or inf"):
        fn(bad, s, c)
    with pytest.raises(ValueError):
        getattr(fpp.sahi, name)(np.zeros((3, 5), np.float32))
    empty = getattr(fpp.sahi, name)(np.zeros((0, 6), np.float32))
    assert (empty if isinstance(empty, np.ndarray) else empty.keep).shape == (0,)


def test_obb_unchanged_by_the_fast_path():
    b, s, c = _data(20)
    corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)
    for name in ("nms", "greedy_nmm"):
        r = getattr(fpp, name)(corners, s, c, threshold=0.4)
        h = getattr(fpp, name)(b, s, c, threshold=0.4, semantics="supervision")
        assert r.boxes.shape[1:] == (4, 2)
        assert np.array_equal(np.sort(r.keep), np.sort(h.keep))


def _sahi_arr(n, seed, dtype):
    b, s, c = _data(n, seed)
    s[: n // 4] = s[n // 4 : 2 * (n // 4)]  # tied scores
    b[1] = b[0]  # an exact duplicate
    return np.concatenate([b, s[:, None], c[:, None].astype(np.float32)], axis=1).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", SAHI)
@pytest.mark.parametrize("agnostic", [False, True])
def test_sahi_fast_path_equals_the_general_path(name, dtype, agnostic):
    from fastpipo._api import _merge_impl

    for seed, n in ((0, 2), (1, 40), (2, 300)):
        arr = _sahi_arr(n, seed, dtype)
        for view in (arr, np.asfortranarray(arr), np.concatenate([arr, arr], axis=1)[:, :6], arr[::-1]):
            kw = dict(threshold=0.4, metric="iou", class_agnostic=agnostic)
            for rule in ("sahi",) if name == "nms" else ("sahi", "sahi_0_15", "sahi_0_14_1"):
                got = getattr(fpp.sahi, name)(view, **kw, **({} if name == "nms" else {"semantics": rule}))
                want = _merge_impl(name, view[:, :4], view[:, 4], view[:, 5], native=False, semantics=rule, **kw)
                _same(got, want.keep if name == "nms" else want)


@pytest.mark.parametrize("name", SAHI)
def test_sahi_float_input_takes_one_core_call(name, monkeypatch):
    def general(*args, **kw):
        raise AssertionError("the general path was used")

    monkeypatch.setattr(fpp.sahi, "_merge_impl", general)
    getattr(fpp.sahi, name)(_sahi_arr(30, 0, np.float32))
    getattr(fpp.sahi, name)(_sahi_arr(30, 0, np.float64))


@pytest.mark.parametrize("name", SAHI)
def test_sahi_fast_path_rejects_like_the_general_path(name):
    arr = _sahi_arr(30, 0, np.float32)
    fn = getattr(fpp.sahi, name)
    for col, value, message in ((5, 0.5, "integer-valued"), (5, np.nan, "integer-valued"), (5, np.inf, "integer-valued"),
                                (5, 2.0**63, "fit in int64"), (0, np.nan, "boxes contain NaN or inf"),
                                (3, -np.inf, "boxes contain NaN or inf"), (4, np.nan, "scores contain NaN or inf")):
        bad = arr.astype(np.float64)
        bad[7, col] = value
        with pytest.raises(ValueError, match=message):
            fn(bad)
    both = arr.copy()
    both[3, 5] = 0.5
    both[2, 0] = np.nan
    with pytest.raises(ValueError, match="integer-valued"):  # class ids are checked first, as before
        fn(both)
    with pytest.raises(TypeError):
        fn(arr > 0)
    with pytest.raises(ValueError, match="threshold"):
        fn(arr, threshold=np.nan)
    assert np.array_equal(fn(arr.astype(np.int64)) if name == "nms" else fn(arr.astype(np.int64)).keep,
                          fn(arr.astype(np.int64).astype(np.float32)) if name == "nms"
                          else fn(arr.astype(np.int64).astype(np.float32)).keep)


def test_sahi_fast_path_logs_the_column_copy(caplog):
    with caplog.at_level(logging.DEBUG, logger="fastpipo"):
        fpp.sahi.nms(_sahi_arr(10, 0, np.float32))
    assert any("copying" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("semantics", ["sahi", "supervision", "ultralytics"])
def test_tile_grid_fast_construction_keeps_tiles_read_only(semantics):
    kw = {"overlap_px": 100} if semantics == "supervision" else {"overlap_ratio": 0.2}
    tiles = fpp.tile_grid((1080, 1920), 512, semantics=semantics, **kw)
    for t in (tiles, tiles.with_full_image()):
        assert t.xyxy.dtype == np.int64 and t.xyxy.shape[1] == 4
        assert t.image_shape == (1080, 1920) and all(type(v) is int for v in t.image_shape)
        with pytest.raises(ValueError):
            t.xyxy.flags.writeable = True
        assert t == fpp.Tiles(np.array(t.xyxy), t.image_shape, t.semantics, has_full_image=t.has_full_image)
