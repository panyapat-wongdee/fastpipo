"""Flip testing of pose models against mmpose 1.3.2 (``flip_heatmaps``, ``flip_vectors``) and transformers (``flip_back``)."""

import numpy as np
import pytest

import fastpipo as fpp
import mmpose_reference

torch = pytest.importorskip("torch")

COCO = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


@pytest.fixture(scope="module")
def tta():
    return mmpose_reference.load_tta()


@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_heatmaps_equal_mmpose(tta, shift, seed):
    rng = np.random.default_rng(seed)
    n, h, w = int(rng.integers(1, 5)), int(rng.integers(2, 65)), int(rng.integers(2, 49))
    maps, flipped = rng.normal(0, 1, (2, n, 17, h, w)).astype(np.float32)
    back = tta.flip_heatmaps(torch.from_numpy(flipped.copy()), COCO, shift_heatmap=shift)
    want = ((torch.from_numpy(maps) + back) * 0.5).numpy()  # HeatmapHead.predict
    got = fpp.average_flipped_heatmaps(maps, flipped, COCO, shift=shift)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("seed", range(4))
def test_simcc_equals_mmpose(tta, dtype, seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    x, flipped_x = rng.normal(0, 1, (2, n, 17, 384)).astype(dtype)
    y, flipped_y = rng.normal(0, 1, (2, n, 17, 512)).astype(dtype)
    back_x, back_y = tta.flip_vectors(torch.from_numpy(flipped_x), torch.from_numpy(flipped_y), COCO)
    want = [((torch.from_numpy(a) + b) * 0.5).numpy() for a, b in ((x, back_x), (y, back_y))]  # RTMCCHead.predict
    got = fpp.average_flipped_simcc(x, y, flipped_x, flipped_y, COCO)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


def test_heatmaps_equal_transformers():
    """ViTPose called with ``flip_pairs`` returns the maps flipped back; the caller averages."""
    modeling = pytest.importorskip("transformers.models.vitpose.modeling_vitpose")
    pairs = torch.tensor([[a, b] for a, b in enumerate(COCO) if a <= b])
    rng = np.random.default_rng(5)
    maps, flipped = rng.normal(0, 1, (2, 3, 17, 64, 48)).astype(np.float32)
    want = ((torch.from_numpy(maps) + modeling.flip_back(torch.from_numpy(flipped), pairs)) * 0.5).numpy()
    np.testing.assert_array_equal(fpp.average_flipped_heatmaps(maps, flipped, COCO), want)
