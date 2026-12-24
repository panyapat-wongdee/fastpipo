"""v0.20: decode_vitpose refines all boxes in one pass; the bits equal the per-box refinement of the references.

`_dark_batch` must equal `_dark_row` called per box (the shapes of the references' own B = 1 call), including joints at
-1 whose flat index wraps inside their own box (decision D4 of v0.15), and the batched rtmlib blur must equal
`cv2.GaussianBlur` called per map.
"""

import numpy as np
import pytest

from fastpipo import _top_down as td


def _maps(n, k, h=64, w=48, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(0, w - 1, (n, k, 1, 1)), rng.uniform(0, h - 1, (n, k, 1, 1))
    maps = np.exp(-0.5 * (((xx - cx) / 2.5) ** 2 + ((yy - cy) / 2.5) ** 2))
    return (maps + rng.normal(0, 0.004, maps.shape)).astype(np.float32)


def _coords(n, k, h, w, seed=1):
    rng = np.random.default_rng(seed)
    c = np.stack([rng.integers(0, w, (n, k)), rng.integers(0, h, (n, k))], axis=-1).astype(np.float32)
    c[:, 0] = -1  # first joint of every box at -1
    c[:, -1] = -1  # and the last
    c[0, k // 2] = -1
    return c


@pytest.mark.parametrize("n", [1, 3, 17])
@pytest.mark.parametrize("k", [1, 17, 133])
def test_dark_batch_equals_the_per_box_refinement(n, k):
    h, w = (64, 48) if k < 100 else (16, 12)
    blurred = _maps(n, k, h, w, seed=n * 1000 + k)
    coords = _coords(n, k, h, w, seed=n + k)
    want = np.stack([td._dark_row(blurred[i], coords[i]) for i in range(n)])
    got = td._dark_batch(blurred, coords)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert got.tobytes() == want.tobytes()


def test_dark_batch_wraps_inside_each_box():
    # A joint at -1 in box 1 must read the end of box 1's maps, not box 0's: make the two boxes' maps differ.
    n, k, h, w = 2, 3, 8, 6
    blurred = np.ones((n, k, h, w), np.float32)
    blurred[0] *= 0.5
    blurred[1, -1] = np.linspace(0.1, 2.0, h * w, dtype=np.float32).reshape(h, w)
    coords = np.full((n, k, 2), 2, np.float32)
    coords[1, 0] = -1
    want = np.stack([td._dark_row(blurred[i], coords[i]) for i in range(n)])
    assert td._dark_batch(blurred, coords).tobytes() == want.tobytes()


@pytest.mark.parametrize("k", [17, 133])
def test_batched_rtmlib_blur_equals_the_per_map_call(k):
    cv2 = pytest.importorskip("cv2")
    maps = _maps(3, k, 64, 48, seed=k)
    want = np.empty_like(maps)
    for i in range(3):
        for j in range(k):
            want[i, j] = cv2.GaussianBlur(maps[i, j], (11, 11), 0)
    got = td._blur(maps, "rtmlib", 11)
    assert got.tobytes() == want.tobytes()


def test_dark_batch_on_many_random_batches():
    for seed in range(30):
        rng = np.random.default_rng(seed)
        n, k = int(rng.integers(1, 9)), int(rng.integers(1, 30))
        h, w = int(rng.integers(2, 40)), int(rng.integers(2, 40))
        blurred = (rng.random((n, k, h, w)) * rng.choice([1e-4, 1.0, 80.0])).astype(np.float32)
        coords = _coords(n, k, h, w, seed=seed)
        want = np.stack([td._dark_row(blurred[i], coords[i]) for i in range(n)])
        assert td._dark_batch(blurred, coords).tobytes() == want.tobytes(), seed


def test_rtmlib_blur_copies_when_opencv_returns_a_new_array(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    maps = _maps(2, 3, 16, 12, seed=5)
    want = td._blur(maps, "rtmlib", 11)
    real = cv2.GaussianBlur

    class Fake:
        def __getattr__(self, name):
            return getattr(cv2, name)

        @staticmethod
        def GaussianBlur(src, ksize, sigma, dst=None):  # an OpenCV build that ignores dst
            return real(src, ksize, sigma)

    monkeypatch.setattr(td, "_cv2", lambda: Fake())
    assert td._blur(maps, "rtmlib", 11).tobytes() == want.tobytes()


@pytest.mark.parametrize("kernel", [1, 3, 11, 31])
def test_blurring_only_the_read_pixels_equals_blurring_the_maps(kernel):
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n, k, h, w = rng.integers(1, 6), rng.integers(1, 9), rng.integers(2, 20), rng.integers(2, 20)
        maps = rng.random((n, k, h, w), np.float32)
        coords = np.stack([rng.integers(-1, w, (n, k)), rng.integers(-1, h, (n, k))], -1).astype(np.float32)
        coords[rng.random((n, k)) < 0.2] = -1  # joints without a maximum above the threshold
        want = td._dark_batch(td._blur(maps, "transformers", kernel), coords)
        got = td._dark_batch(maps, coords, td._gaussian_weights((kernel - 1) // 2))
        assert got.tobytes() == want.tobytes(), seed
