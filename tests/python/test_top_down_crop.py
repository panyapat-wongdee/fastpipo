"""Native cases for TopDownMeta and top_down_crop (no rtmlib or transformers needed; cv2 builds the matrices)."""

import sys

import numpy as np
import pytest

import fastpipo as fpp

cv2 = pytest.importorskip("cv2")

BOXES = np.array([[50.0, 40.0, 150.0, 200.0], [10.0, 10.0, 60.0, 30.0]], dtype=np.float32)


def image(h=240, w=320, c=3, dtype=np.uint8):
    rng = np.random.default_rng(3)
    shape = (h, w) if c is None else (h, w, c)
    if dtype == np.uint8:
        return rng.integers(0, 256, shape, dtype=np.uint8)
    return rng.random(shape).astype(dtype)


@pytest.mark.parametrize("rule", ["rtmlib", "transformers"])
def test_from_boxes_validation(rule):
    kw = dict(input_size=(256, 192), rule=rule)
    fpp.TopDownMeta.from_boxes(BOXES, **kw)
    with pytest.raises(ValueError):
        fpp.TopDownMeta.from_boxes(np.zeros((3, 5)), **kw)
    with pytest.raises(ValueError):
        fpp.TopDownMeta.from_boxes(np.array([[0, 0, np.nan, 10]]), **kw)
    with pytest.raises(ValueError):
        fpp.TopDownMeta.from_boxes(np.array([[0, 0, np.inf, 10]]), **kw)
    for bad in (0, (0, 192), (256, -1), (256,), "x", (1.5, 2)):
        with pytest.raises(ValueError):
            fpp.TopDownMeta.from_boxes(BOXES, input_size=bad, rule=rule)
    with pytest.raises(ValueError):
        fpp.TopDownMeta.from_boxes(BOXES, input_size=(256, 192), rule="mmpose")
    with pytest.raises(ValueError):
        fpp.TopDownMeta.from_boxes(BOXES, box_format="cxcywh", **kw)
    with pytest.raises(TypeError):
        fpp.TopDownMeta.from_boxes(BOXES, padding=True, **kw)
    with pytest.raises(TypeError):
        fpp.TopDownMeta.from_boxes(BOXES, input_size=(256, 192), rule=1)
    with pytest.raises(TypeError):
        fpp.TopDownMeta.from_boxes(np.zeros((1, 4), dtype=bool), **kw)
    with pytest.raises(ValueError):
        fpp.TopDownMeta.from_boxes(BOXES, padding=0.0, **kw)
    with pytest.raises(ValueError, match="width and height"):
        fpp.TopDownMeta.from_boxes(np.array([[5.0, 5.0, 5.0, 5.0]]), **kw)
    with pytest.raises(ValueError, match="inverted"):
        fpp.TopDownMeta.from_boxes(np.array([[50.0, 5.0, 10.0, 15.0]]), **kw)


@pytest.mark.parametrize("rule", ["rtmlib", "transformers"])
def test_from_boxes_empty(rule):
    for empty in ([], np.zeros((0, 4), np.float32), np.zeros(0)):
        m = fpp.TopDownMeta.from_boxes(empty, input_size=(256, 192), rule=rule)
        assert len(m) == 0
        assert m.centers.shape == (0, 2) and m.scales.shape == (0, 2) and m.matrices.shape == (0, 2, 3)
        assert m.matrices.dtype == np.float64


@pytest.mark.parametrize("rule", ["rtmlib", "transformers"])
def test_points_to_original_inverts_matrix(rule):
    m = fpp.TopDownMeta.from_boxes(BOXES, input_size=(256, 192), rule=rule)
    pts = np.random.default_rng(0).uniform(0, 200, (2, 5, 3))
    out = m.points_to_original(pts)
    assert out.shape == pts.shape and out.dtype == np.float64
    for i in range(2):
        inv = cv2.invertAffineTransform(m.matrices[i])
        want = pts[i, :, :2] @ inv[:, :2].T + inv[:, 2]
        np.testing.assert_allclose(out[i, :, :2], want, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(out[..., 2], pts[..., 2])
    with pytest.raises(ValueError):
        m.points_to_original(np.zeros((3, 5, 2)))  # N differs from the meta
    with pytest.raises(ValueError):
        m.points_to_original(np.zeros((2, 5, 1)))
    with pytest.raises(ValueError):
        m.points_to_original(np.full((2, 5, 2), np.nan))
    assert fpp.TopDownMeta.from_boxes([], input_size=64, rule=rule).points_to_original(np.zeros((0, 4, 2))).shape == (0, 4, 2)


@pytest.mark.parametrize("rule", ["rtmlib", "transformers"])
def test_to_dict_round_trip(rule):
    m = fpp.TopDownMeta.from_boxes(BOXES, input_size=(256, 192), rule=rule)
    d = m.to_dict()
    m2 = fpp.TopDownMeta.from_dict(d)
    for name in ("centers", "scales", "matrices"):
        a, b = getattr(m, name), getattr(m2, name)
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    assert m2.input_size == m.input_size and m2.rule == m.rule
    import json

    json.dumps(d)  # plain lists and numbers
    with pytest.raises(ValueError):
        fpp.TopDownMeta.from_dict({**d, "rule": "x"})


def test_box_format_xywh_equals_xyxy_for_exact_values():
    xywh = np.array([[50.0, 40.0, 100.0, 160.0]], np.float64)
    xyxy = np.array([[50.0, 40.0, 150.0, 200.0]], np.float64)
    a = fpp.TopDownMeta.from_boxes(xywh, input_size=(256, 192), rule="transformers", box_format="xywh")
    b = fpp.TopDownMeta.from_boxes(xyxy, input_size=(256, 192), rule="transformers")
    np.testing.assert_array_equal(a.matrices, b.matrices)


@pytest.mark.parametrize("rule", ["rtmlib", "transformers"])
def test_crop_channel_shapes(rule):
    for c, want in ((None, (2, 256, 192)), (1, (2, 256, 192, 1)), (3, (2, 256, 192, 3)), (4, (2, 256, 192, 4))):
        img = image(c=c)
        crops, meta = fpp.top_down_crop(img, BOXES, input_size=(256, 192), rule=rule)
        assert crops.shape == want and crops.dtype == np.uint8 and len(meta) == 2


def test_crop_out():
    img = image()
    out = np.zeros((2, 256, 192, 3), np.uint8)
    crops, _ = fpp.top_down_crop(img, BOXES, input_size=(256, 192), rule="rtmlib", out=out)
    assert crops is out
    ref, _ = fpp.top_down_crop(img, BOXES, input_size=(256, 192), rule="rtmlib")
    np.testing.assert_array_equal(out, ref)
    for bad in (np.zeros((2, 256, 192, 3), np.float32), np.zeros((1, 256, 192, 3), np.uint8), np.zeros((2, 256, 192), np.uint8)):
        with pytest.raises(ValueError):
            fpp.top_down_crop(img, BOXES, input_size=(256, 192), rule="rtmlib", out=bad)
    with pytest.raises(ValueError):
        fpp.top_down_crop(img, BOXES, input_size=(256, 192), rule="rtmlib", out=img)  # shares memory
    with pytest.raises(TypeError):
        fpp.top_down_crop(img, BOXES, input_size=(256, 192), rule="rtmlib", out=[0])


def test_crop_dtypes():
    f = image(dtype=np.float32)
    crops, _ = fpp.top_down_crop(f, BOXES, input_size=(256, 192), rule="rtmlib")
    assert crops.dtype == np.float32
    with pytest.raises(ValueError, match="uint8"):
        fpp.top_down_crop(f, BOXES, input_size=(256, 192), rule="transformers")
    with pytest.raises(ValueError):
        fpp.top_down_crop(image().astype(np.int32), BOXES, input_size=(256, 192), rule="rtmlib")
    with pytest.raises(ValueError):
        fpp.top_down_crop(np.zeros((4, 4, 3, 1), np.uint8), BOXES, input_size=(256, 192), rule="rtmlib")
    with pytest.raises(ValueError):
        fpp.top_down_crop(np.zeros((0, 4, 3), np.uint8), BOXES, input_size=(256, 192), rule="rtmlib")


def test_crop_transformers_rejects_float():
    with pytest.raises(ValueError, match="uint8"):
        fpp.top_down_crop(image(dtype=np.float32), BOXES, input_size=(256, 192), rule="transformers")


def test_crop_without_cv2(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ImportError) as e:
        fpp.top_down_crop(image(), BOXES, input_size=(256, 192), rule="transformers")
    assert "opencv-python" in str(e.value) and "opencv-python-headless" in str(e.value)
    with pytest.raises(ImportError):
        fpp.TopDownMeta.from_boxes(BOXES, input_size=(256, 192), rule="rtmlib")
    fpp.TopDownMeta.from_boxes(BOXES, input_size=(256, 192), rule="transformers")  # no cv2 needed


@pytest.mark.parametrize("rule", ["rtmlib", "transformers"])
def test_crop_degenerate_box(rule):
    img = image()
    with pytest.raises(ValueError):
        fpp.top_down_crop(img, [[20.0, 20.0, 20.0, 20.0]], input_size=(256, 192), rule=rule)
    thin = np.array([[100.0, 20.0, 100.0, 120.0], [100.0, 50.0, 180.0, 50.0], [100.0, 20.0, 100.5, 21.0]])
    crops, meta = fpp.top_down_crop(img, thin, input_size=(256, 192), rule=rule)
    assert crops.shape == (3, 256, 192, 3) and np.isfinite(meta.matrices).all()


@pytest.mark.parametrize("rule", ["rtmlib", "transformers"])
def test_crop_box_outside_image(rule):
    img = np.full((100, 100, 3), 200, np.uint8)
    far = np.array([[-500.0, -500.0, -300.0, -300.0], [400.0, 400.0, 600.0, 700.0]])
    crops, _ = fpp.top_down_crop(img, far, input_size=(64, 48), rule=rule)
    assert not crops.any()


def test_crop_input_unchanged():
    img = image()
    boxes = BOXES.copy()
    img0 = img.copy()
    fpp.top_down_crop(img, boxes, input_size=(256, 192), rule="transformers")
    fpp.top_down_crop(img, boxes, input_size=(256, 192), rule="rtmlib")
    np.testing.assert_array_equal(img, img0)
    np.testing.assert_array_equal(boxes, BOXES)


def test_crop_empty_boxes():
    crops, meta = fpp.top_down_crop(image(), [], input_size=(256, 192), rule="rtmlib")
    assert crops.shape == (0, 256, 192, 3) and len(meta) == 0
    crops, _ = fpp.top_down_crop(image(c=None), [], input_size=(256, 192), rule="transformers")
    assert crops.shape == (0, 256, 192)


def test_non_contiguous_image_gives_the_same_crop():
    img = image(c=3)
    view = np.asfortranarray(img)
    a, _ = fpp.top_down_crop(img, BOXES, input_size=(256, 192), rule="rtmlib")
    b, _ = fpp.top_down_crop(view, BOXES, input_size=(256, 192), rule="rtmlib")
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("rule", ["rtmlib", "transformers"])
def test_sub_ulp_box_raises_value_error(rule):
    """A box so small its matrix is singular or not finite is rejected up front, not at points_to_original."""
    with pytest.raises(ValueError, match="too small"):
        fpp.TopDownMeta.from_boxes(np.array([[10.0, 10.0, 10.0 + 1e-12, 10.0 + 1e-12]]), input_size=IN_SIZE, rule=rule)


IN_SIZE = (256, 192)
