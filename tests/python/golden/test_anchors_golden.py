"""grid_anchors and ssd_default_boxes against torchvision 0.26.0 AnchorGenerator and DefaultBoxGenerator, bit for bit."""

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo._anchors import _TV_ANCHORS

torch = pytest.importorskip("torch")
detection = pytest.importorskip("torchvision.models.detection")
from torchvision.models.detection.anchor_utils import AnchorGenerator, DefaultBoxGenerator  # noqa: E402
from torchvision.models.detection.image_list import ImageList  # noqa: E402


def feature_sizes(image, strides):
    """Feature map sizes a conv backbone gives: ceil(size / stride) (7 x 9 for 200 x 280 at stride 32)."""
    return [(-(-image[0] // s), -(-image[1] // s)) for s in strides]


def reference_anchors(generator, image, features):
    maps = [torch.zeros(1, 4, h, w) for h, w in features]
    out = generator(ImageList(torch.zeros(1, 3, *image), [image]), maps)
    return out[0].numpy()


@pytest.mark.parametrize("image", [(800, 1088), (512, 640), (800, 1000), (333, 517), (200, 280)])
@pytest.mark.parametrize("name, strides", [("retinanet_resnet50_fpn", (8, 16, 32, 64, 128)), ("fcos_resnet50_fpn", (8, 16, 32, 64, 128))])
def test_grid_anchors_equal_anchor_generator(name, strides, image):
    preset = _TV_ANCHORS[name]
    features = feature_sizes(image, strides)
    ref = reference_anchors(AnchorGenerator(preset["sizes"], preset["aspect_ratios"]), image, features)
    got = fpp.grid_anchors(image, features, preset["sizes"], preset["aspect_ratios"])
    assert got.dtype == np.float32 and np.array_equal(got, ref)


@pytest.mark.parametrize("name", ["ssd300_vgg16", "ssdlite320_mobilenet_v3_large"])
@pytest.mark.parametrize("image", [(300, 300), (320, 320), (300, 400)])
def test_ssd_default_boxes_equal_default_box_generator(name, image):
    preset = dict(_TV_ANCHORS[name])
    ratios = preset.pop("aspect_ratios")
    generator = DefaultBoxGenerator(ratios, **preset)
    features = [(38, 38), (19, 19), (10, 10), (5, 5), (3, 3), (1, 1)] if name == "ssd300_vgg16" else [
        (20, 20), (10, 10), (5, 5), (3, 3), (2, 2), (1, 1)]
    ref = reference_anchors(generator, image, features)
    got = fpp.ssd_default_boxes(image, features, ratios, **preset)
    assert got.dtype == np.float32 and np.array_equal(got, ref)


@pytest.mark.parametrize("clip", [True, False])
@pytest.mark.parametrize("kw", [{}, {"min_ratio": 0.1, "max_ratio": 0.8}, {"steps": [16, 32, 64]}])
def test_ssd_default_boxes_options(kw, clip):
    ratios = [[2], [2, 3], [3]]
    features = [(20, 24), (10, 12), (5, 6)]
    image = (320, 384)
    ref = reference_anchors(DefaultBoxGenerator(ratios, clip=clip, **kw), image, features)
    assert np.array_equal(fpp.ssd_default_boxes(image, features, ratios, clip=clip, **kw), ref)


def test_presets_match_the_installed_builders():
    from torchvision.models.detection import fcos_resnet50_fpn, retinanet_resnet50_fpn, ssd300_vgg16, ssdlite320_mobilenet_v3_large

    for name, build in (("retinanet_resnet50_fpn", retinanet_resnet50_fpn), ("fcos_resnet50_fpn", fcos_resnet50_fpn)):
        model = build(weights=None, weights_backbone=None)
        assert tuple(map(tuple, model.anchor_generator.sizes)) == tuple(map(tuple, _TV_ANCHORS[name]["sizes"]))
        assert tuple(map(tuple, model.anchor_generator.aspect_ratios)) == tuple(map(tuple, _TV_ANCHORS[name]["aspect_ratios"]))
    for name, build in (("ssd300_vgg16", ssd300_vgg16), ("ssdlite320_mobilenet_v3_large", ssdlite320_mobilenet_v3_large)):
        model = build(weights=None, weights_backbone=None)
        preset = _TV_ANCHORS[name]
        g = model.anchor_generator
        assert [list(r) for r in g.aspect_ratios] == [list(r) for r in preset["aspect_ratios"]]
        if "scales" in preset:
            assert g.scales == preset["scales"] and g.steps == preset["steps"]
        else:
            ref = DefaultBoxGenerator(preset["aspect_ratios"], min_ratio=preset["min_ratio"], max_ratio=preset["max_ratio"])
            assert g.scales == ref.scales
