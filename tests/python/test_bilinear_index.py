"""The bilinear source index follows torch 2.15 (two roundings, no FMA); needs no torch."""

import numpy as np
import pytest

from fastpipo import _core

import bilinear_reference as ref


@pytest.mark.parametrize("src_shape,out_shape", [((28, 28), (137, 137)), ((160, 160), (427, 640)), ((640, 480), (333, 250))])
def test_resize_equals_the_numpy_reference_bit_for_bit(src_shape, out_shape):
    src = np.random.default_rng(5).normal(size=(3, *src_shape)).astype(np.float32)
    got = _core.bilinear_f32(src, *out_shape)
    assert np.array_equal(got.view(np.uint32), ref.resize(src, *out_shape).view(np.uint32))


def test_the_index_is_not_fused():
    # 28 -> 137: output columns 20, 21 and 78 are the ones where a fused index differs in the last bit
    i0, _, _, l1 = ref.axis(28, 137)
    assert l1[20] == np.float32(0.68978118896484375) and l1[21] == np.float32(0.89416027069091797)
