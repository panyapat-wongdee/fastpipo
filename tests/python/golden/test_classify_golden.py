import numpy as np
import pytest

import fastpipo as fpp

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("activation", ["softmax", "sigmoid"])
def test_probs_match_torch(activation):
    x = np.random.default_rng(0).normal(size=(8, 1000)).astype(np.float32) * 3
    r = fpp.classify(x, activation=activation, top_k=5)
    t = getattr(torch, activation)(torch.from_numpy(x), dim=-1) if activation == "softmax" else torch.sigmoid(torch.from_numpy(x))
    np.testing.assert_allclose(r.probs, t.numpy(), rtol=1e-6, atol=0)
    assert np.array_equal(r.indices, torch.topk(torch.from_numpy(x), 5).indices.numpy())
