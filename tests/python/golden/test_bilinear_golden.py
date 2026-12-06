import numpy as np
import pytest

from fastpipo import _core

torch = pytest.importorskip("torch")

SIZES = [
    ((1, 1), (5, 5)),
    ((28, 28), (137, 137)),
    ((30, 30), (211, 77)),
    ((160, 160), (640, 640)),
    ((160, 160), (427, 640)),
    ((640, 480), (333, 250)),
    ((3, 3), (2, 2)),
    ((2, 2), (3, 3)),
    ((17, 23), (17, 23)),
    ((137, 137), (28, 28)),
    ((30, 30), (30, 20)),
    ((30, 30), (20, 30)),
]


# Bit-exact with torch: every upscale from 28 pixels or more, and the mild shrink 640x480 -> 333x250.
def _exact(src_shape, out_shape):
    big_up = out_shape[0] > src_shape[0] and out_shape[1] > src_shape[1] and min(src_shape) >= 28
    return big_up or (src_shape, out_shape) in [((640, 480), (333, 250)), ((17, 23), (17, 23)), ((30, 30), (30, 20))]


@pytest.mark.parametrize("src_shape,out_shape", SIZES)
def test_matches_torch_interpolate(src_shape, out_shape):
    rng = np.random.default_rng(5)
    src = rng.normal(size=(3, *src_shape)).astype(np.float32)
    got = _core.bilinear_f32(src, *out_shape)
    want = torch.nn.functional.interpolate(
        torch.from_numpy(src)[:, None], size=out_shape, mode="bilinear", align_corners=False
    )[:, 0].numpy()
    if _exact(src_shape, out_shape):
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
    else:
        # Tiny inputs, vertical-only resizing and strong shrinks follow another torch rounding
        # order: the results differ by a few units in the last place of the input magnitude.
        # Measured on torch 2.11 CPU (design note): at most 2 ulp of 1.0 on N(0, 1) input.
        assert np.abs(got - want).max() <= 4 * np.float32(2.0**-23) * np.abs(src).max()
