"""TopDownMeta and top_down_crop against rtmlib 0.0.16 (bit-exact) and transformers 5.26 (geometry bit-exact, crop bounded)."""

import numpy as np
import pytest

import fastpipo as fpp
import rtmlib_reference

cv2 = pytest.importorskip("cv2")

H, W = 480, 640
SIZES = [(256, 192), (384, 288)]  # fastpipo (h, w); rtmlib's model_input_size is (w, h)


def make_image(dtype=np.uint8, seed=1):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    return img if dtype == np.uint8 else (img.astype(np.float32) / 255.0)


def make_boxes(kind, n=24, seed=2):
    """xyxy float64 boxes: inside the image, across its border, or entirely outside."""
    rng = np.random.default_rng(seed + {"inside": 0, "across": 1, "outside": 2}[kind])
    if kind == "inside":
        x1, y1 = rng.uniform(0, 400, n), rng.uniform(0, 250, n)
        w, h = rng.uniform(10, 200, n), rng.uniform(20, 220, n)
    elif kind == "across":
        x1, y1 = rng.uniform(-120, 600, n), rng.uniform(-120, 450, n)
        w, h = rng.uniform(10, 300, n), rng.uniform(20, 350, n)
    else:
        x1, y1 = rng.uniform(-600, -300, n), rng.uniform(0, 400, n)
        w, h = rng.uniform(10, 200, n), rng.uniform(20, 250, n)
    return np.stack([x1, y1, x1 + w, y1 + h], axis=1)


def variants(boxes):
    """float32 array, float64 array and a Python list of lists."""
    return {"f32": boxes.astype(np.float32), "f64": boxes, "list": boxes.tolist()}


def rtmlib_one(rt, row, in_hw, img):
    in_h, in_w = in_hw
    bbox = np.array(row)
    center, scale = rt.pre_processings.bbox_xyxy2cs(bbox, padding=1.25)
    crop, scale2 = rt.pre_processings.top_down_affine((in_w, in_h), scale, center, img)
    m = rt.pre_processings.get_warp_matrix(center, scale2, 0, output_size=(in_w, in_h))
    return center, scale2, m, crop


@pytest.mark.parametrize("in_hw", SIZES)
@pytest.mark.parametrize("kind", ["inside", "across", "outside"])
def test_rtmlib_geometry(in_hw, kind):
    rt = rtmlib_reference.load()
    img = make_image()
    boxes = make_boxes(kind)
    for name, arg in variants(boxes).items():
        meta = fpp.TopDownMeta.from_boxes(arg, input_size=in_hw, rule="rtmlib")
        assert meta.rule == "rtmlib" and meta.input_size == in_hw
        rows = arg if name == "list" else list(arg)
        for i, row in enumerate(rows):
            center, scale, m, _ = rtmlib_one(rt, row, in_hw, img)
            assert meta.centers[i].dtype == center.dtype, name
            np.testing.assert_array_equal(meta.centers[i], center, err_msg=f"{name} center {i}")
            np.testing.assert_array_equal(meta.scales[i], scale, err_msg=f"{name} scale {i}")
            np.testing.assert_array_equal(meta.matrices[i], m, err_msg=f"{name} matrix {i}")


@pytest.mark.parametrize("in_hw", SIZES)
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("kind", ["inside", "across", "outside"])
def test_rtmlib_crop_bit_exact(in_hw, dtype, kind):
    rt = rtmlib_reference.load()
    img = make_image(dtype)
    boxes = make_boxes(kind, n=10).astype(np.float32)
    crops, meta = fpp.top_down_crop(img, boxes, input_size=in_hw, rule="rtmlib")
    assert crops.dtype == dtype and crops.shape == (10, *in_hw, 3)
    for i, row in enumerate(boxes):
        *_, ref = rtmlib_one(rt, row, in_hw, img)
        np.testing.assert_array_equal(crops[i], ref, err_msg=f"crop {i}")


def test_rtmlib_crop_box_outside_image():
    img = make_image()
    crops, _ = fpp.top_down_crop(img, make_boxes("outside", n=6), input_size=(256, 192), rule="rtmlib")
    assert not crops.any()


@pytest.fixture(scope="module")
def tv():
    pytest.importorskip("scipy")
    pytest.importorskip("transformers")
    from transformers.models.vitpose import image_processing_vitpose as m

    return m


@pytest.mark.parametrize("in_hw", SIZES)
@pytest.mark.parametrize("box_format", ["xywh", "xyxy"])
@pytest.mark.parametrize("kind", ["inside", "across", "outside"])
def test_transformers_geometry(tv, in_hw, box_format, kind):
    in_h, in_w = in_hw
    xyxy = make_boxes(kind)
    xywh = np.concatenate([xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]], axis=1)
    given = xywh if box_format == "xywh" else xyxy
    for name, arg in variants(given).items():
        meta = fpp.TopDownMeta.from_boxes(arg, input_size=in_hw, rule="transformers", box_format=box_format)
        # the reference sees xywh: for xyxy input the conversion is made on the same dtype
        if box_format == "xyxy":
            conv = np.asarray(arg)
            ref_boxes = np.concatenate([conv[:, :2], conv[:, 2:] - conv[:, :2]], axis=1)
        else:
            ref_boxes = arg if name == "list" else list(arg)
        for i in range(len(xyxy)):
            box = ref_boxes[i]
            c, s = tv.box_to_center_and_scale(box, image_width=in_w, image_height=in_h)
            m = tv.get_warp_matrix(0, c * 2.0, np.array((in_w, in_h)) - 1.0, s * 200.0)
            assert meta.centers.dtype == np.float32 and meta.scales.dtype == np.float32
            np.testing.assert_array_equal(meta.centers[i], c, err_msg=f"{name} center {i}")
            np.testing.assert_array_equal(meta.scales[i], s, err_msg=f"{name} scale {i}")
            np.testing.assert_array_equal(meta.matrices[i], m.astype(np.float64), err_msg=f"{name} matrix {i}")


@pytest.mark.parametrize("kind", ["inside", "across", "outside"])
def test_transformers_crop_bound(tv, kind):
    """Every pixel within 1 level of scipy's crop; the fraction off by 1 stays at the probe's value (6e-6) rounded up."""
    in_hw = (256, 192)
    img = make_image()
    xywh = make_boxes(kind, n=30)
    xywh[:, 2:] -= xywh[:, :2]
    crops, meta = fpp.top_down_crop(img, xywh, input_size=in_hw, rule="transformers", box_format="xywh")
    off = worst = total = 0
    for i, box in enumerate(xywh):
        c, s = tv.box_to_center_and_scale(box, image_width=in_hw[1], image_height=in_hw[0])
        m = tv.get_warp_matrix(0, c * 2.0, np.array((in_hw[1], in_hw[0])) - 1.0, s * 200.0)
        ref = tv.scipy_warp_affine(img, m, in_hw)
        d = np.abs(ref.astype(int) - crops[i].astype(int))
        worst = max(worst, int(d.max()))
        off += int((d > 0).sum())
        total += d.size
    print(f"transformers crop {kind}: max difference {worst}, fraction off {off / total:.2e}")
    assert worst <= 1
    assert off / total <= 1e-4
