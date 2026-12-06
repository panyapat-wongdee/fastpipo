"""masks_from_prototypes against Ultralytics `process_mask_native` (run only, never imported by the package)."""

import numpy as np
import pytest

import fastpipo as fpp

torch = pytest.importorskip("torch")
ops = pytest.importorskip("ultralytics.utils.ops")
TOL = 1e-5

# (prototype h, w), (original h, w), model input (h, w)
CASES = [
    ((160, 160), (480, 640), (640, 640)),
    ((120, 160), (1080, 1920), (480, 640)),
    ((160, 128), (375, 500), (640, 512)),
    ((160, 160), (640, 640), (640, 640)),
    ((96, 160), (333, 517), (384, 640)),
]


def _meta(orig, size):
    pre = fpp.Preprocessor(resize=fpp.Letterbox(size), normalize="unit", input_order="rgb", output_order="rgb")
    _, metas = pre([np.zeros((*orig, 3), np.uint8)])
    return metas[0]


@pytest.mark.parametrize("proto_hw,orig,size", CASES)
def test_matches_process_mask_native(proto_hw, orig, size):
    m = _meta(orig, size)
    rng = np.random.default_rng(0)
    n = 6
    protos = rng.normal(size=(32, *proto_hw)).astype(np.float32)
    coef = rng.normal(size=(n, 32)).astype(np.float32)
    H, W = orig
    x1 = rng.uniform(0, W * 0.6, n)
    y1 = rng.uniform(0, H * 0.6, n)
    boxes = np.stack([x1, y1, x1 + rng.uniform(10, W * 0.4, n), y1 + rng.uniform(10, H * 0.4, n)], 1).astype(np.float32)

    # The meta geometry equals Ultralytics' own letterbox span.
    top, left, h, w = ops.letterbox_span(size, orig)
    assert (m.pad[1], m.pad[0], m.resized_shape[0], m.resized_shape[1]) == (top, left, h, w)

    got = fpp.masks_from_prototypes(protos, coef, boxes, m)
    ref = ops.process_mask_native(torch.from_numpy(protos), torch.from_numpy(coef), torch.from_numpy(boxes), orig).numpy().astype(bool)
    diff = got != ref
    # Ambiguous: logit within 1e-5 of zero (the prototype matmul is not bit-identical to torch's).
    logits = torch.from_numpy(coef) @ torch.from_numpy(protos).reshape(32, -1)
    amb_frac = float((logits.abs() < 1e-4).float().mean())
    print(f"{proto_hw} -> {orig}: {int(diff.sum())} differing pixels of {diff.size} (near-zero logit fraction {amb_frac:.2e})")
    assert diff.sum() <= max(8, 1e-6 * diff.size)
