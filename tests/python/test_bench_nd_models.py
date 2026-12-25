"""The 3D detector of ``fusion.nd.e2e.luna16`` runs as its MONAI bundle runs it."""

import types

import numpy as np
import pytest

pytest.importorskip("benchmarks.harness.nd_models", reason="needs the repository checkout")
torch = pytest.importorskip("torch")

from benchmarks.harness import nd_models  # noqa: E402


class Detector:
    """Records how it is called; one box in the frame of its input."""

    inferer = types.SimpleNamespace(roi_size=(8, 8, 4))

    def __init__(self):
        self.use_inferer = []

    def __call__(self, images, use_inferer=False):
        self.use_inferer.append(use_inferer)
        return [{"box": torch.tensor([[0.0, 0.0, 0.0, 2.0, 2.0, 2.0]]), "label_scores": torch.tensor([0.5])}]


@pytest.mark.parametrize("shape, windows", [((8, 8, 3), False), ((8, 8, 4), True), ((16, 4, 8), True)])
def test_scans_as_large_as_the_window_use_the_sliding_window(shape, windows):
    # RetinaNetInferer of the bundle: the whole scan at once only when it has fewer voxels than one window. A LUNA16
    # scan in one piece took 25 GB of GPU memory, and gives other boxes than the bundle does.
    detector = Detector()
    boxes, scores, _ = nd_models.luna_tta(detector, torch.zeros((1, *shape)))
    assert detector.use_inferer == [windows] * 4
    assert len(boxes) == 4 and np.allclose(boxes[0], [[0, 0, 0, 2 / shape[0], 2 / shape[1], 2 / shape[2]]])
