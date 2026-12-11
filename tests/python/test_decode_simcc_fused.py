"""v0.20: decode_simcc reads each SimCC row once (the NaN / inf check is fused into the argmax).

The decoded result must equal the two-pass computation (``np.argmax`` / ``np.amax`` after a finite check), and a
non-finite value anywhere still raises ``ValueError`` naming the input, with no result.
"""

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import _core

IN_HW = (256, 192)


def _meta(n, seed=0):
    pytest.importorskip("cv2")  # TopDownMeta builds the rtmlib matrices with cv2; the kernel tests need no cv2
    rng = np.random.default_rng(seed)
    x1, y1 = rng.uniform(0, 400, n), rng.uniform(0, 250, n)
    boxes = np.stack([x1, y1, x1 + rng.uniform(40, 200, n), y1 + rng.uniform(80, 220, n)], axis=1)
    return fpp.TopDownMeta.from_boxes(boxes.astype(np.float32), input_size=IN_HW, rule="rtmlib")


def _simcc(n, k, dtype=np.float32, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, k, 2 * IN_HW[1])).astype(dtype), rng.normal(size=(n, k, 2 * IN_HW[0])).astype(dtype))


@pytest.mark.parametrize("name", ["row_argmax_finite_f32", "row_argmax_finite_f64"])
def test_kernel_matches_numpy(name):
    dtype = np.float32 if name.endswith("32") else np.float64
    rng = np.random.default_rng(1)
    rows = [rng.normal(size=(40, 384)), rng.integers(0, 3, (40, 97)).astype(float), -rng.random((5, 1)) - 1,
            np.where(rng.random((9, 33)) < 0.5, 0.0, -0.0)]
    for a in rows:
        a = np.ascontiguousarray(a, dtype=dtype)
        idx, val = getattr(_core, name)(a, "x")
        assert np.array_equal(idx, np.argmax(a, axis=1))
        assert val.tobytes() == a[np.arange(a.shape[0]), idx].tobytes()


@pytest.mark.parametrize("name", ["row_argmax_finite_f32", "row_argmax_finite_f64"])
def test_kernel_rejects_non_finite(name):
    dtype = np.float32 if name.endswith("32") else np.float64
    for bad in (np.nan, np.inf, -np.inf):
        a = np.zeros((7, 50), dtype)
        a[3, 17] = bad
        with pytest.raises(ValueError, match="simcc_y contains NaN or inf"):
            getattr(_core, name)(a, "simcc_y")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_decode_simcc_equals_the_two_pass_decode(dtype):
    n, k = 9, 17
    sx, sy = _simcc(n, k, dtype)
    sx[0, 0, 5] = sx[0, 0, 9] = sx[0, 0].max() + 1  # a tie: the first wins
    meta = _meta(n)
    got = fpp.decode_simcc(sx, sy, meta)
    ix, iy = np.argmax(sx, axis=2), np.argmax(sy, axis=2)
    mx, my = np.amax(sx, axis=2), np.amax(sy, axis=2)
    vals = 0.5 * (mx + my)
    locs = np.stack((ix, iy), axis=-1).astype(np.float32)
    locs[vals <= 0.0] = -1
    in_h, in_w = IN_HW
    kp = locs / 2.0 / np.array((in_w, in_h)) * meta.scales[:, None, :] + meta.centers[:, None, :] - meta.scales[:, None, :] / 2
    assert got.keypoints.tobytes() == kp.tobytes()
    assert got.scores.dtype == dtype and got.scores.tobytes() == vals.tobytes()


@pytest.mark.parametrize("which", ["simcc_x", "simcc_y"])
def test_nan_deep_in_a_large_batch_raises(which):
    n, k = 4000 // 17 + 1, 17  # about 4,000 rows per input
    sx, sy = _simcc(n, k)
    target = sx if which == "simcc_x" else sy
    target.reshape(-1, target.shape[-1])[1000, 7] = np.nan
    with pytest.raises(ValueError, match=f"{which} contains NaN or inf"):
        fpp.decode_simcc(sx, sy, _meta(n))


def test_non_contiguous_and_list_input_still_checked():
    sx, sy = _simcc(3, 5)
    wide = np.concatenate([sx, sx], axis=2)[:, :, ::2]  # strided view
    r = fpp.decode_simcc(np.ascontiguousarray(wide), sy, _meta(3))
    assert np.array_equal(fpp.decode_simcc(wide, sy, _meta(3)).keypoints, r.keypoints)
    bad = wide.copy()
    bad[1, 2, 4] = np.inf  # an even column, so the strided view below keeps it
    with pytest.raises(ValueError, match="simcc_x contains NaN or inf"):
        fpp.decode_simcc(np.concatenate([bad, bad], axis=2)[:, :, ::2], sy, _meta(3))  # strided: copied, checked
    with pytest.raises(ValueError, match="simcc_x contains NaN or inf"):
        fpp.decode_simcc(bad.tolist(), sy.astype(np.float64).tolist(), _meta(3))  # lists are float64
    with pytest.raises(ValueError, match="simcc_y contains NaN or inf"):
        half = sy.astype(np.float16)
        half[2, 4, 100] = np.nan
        fpp.decode_simcc(sx.astype(np.float16), half, _meta(3))  # float16 is converted to float32, then checked
