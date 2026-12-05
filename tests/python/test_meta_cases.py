import json

import numpy as np
import pytest

from fastpipo._meta import BatchMeta, ImageMeta


def letterbox_meta():
    # 480x640 image letterboxed to 640x640: scale 1, 80 rows of pad above and below
    return ImageMeta(orig_shape=(480, 640), resized_shape=(480, 640), scale=(1.0, 1.0), crop=(0, 0),
                     pad=(0, 80, 0, 80), batch_pad=(0, 0), output_shape=(640, 640))


def test_letterbox_meta_maps_box_back():
    out = letterbox_meta().to_original(np.array([[0, 80, 640, 560]], dtype=np.float64))
    assert np.array_equal(out, [[0, 0, 640, 480]])


def test_scale_is_divided_out():
    m = ImageMeta((1000, 2000), (500, 1000), (0.5, 0.5), (0, 0), (0, 0, 0, 0), (0, 0), (500, 1000))
    out = m.to_original(np.array([[10, 20, 30, 40]], dtype=np.float64))
    assert np.array_equal(out, [[20, 40, 60, 80]])


def test_odd_pad_uses_left_and_top():
    m = ImageMeta((479, 640), (479, 640), (1.0, 1.0), (0, 0), (0, 80, 0, 81), (0, 0), (640, 640))
    out = m.to_original(np.array([[0, 80, 10, 90]], dtype=np.float64))
    assert np.array_equal(out, [[0, 0, 10, 10]])


def test_crop_offset_is_added_back():
    m = ImageMeta((480, 640), (256, 341), (341 / 640, 256 / 480), (58, 16), (0, 0, 0, 0), (0, 0), (224, 224))
    out = m.to_original(np.array([[0.0, 0.0, 224.0, 224.0]]))
    assert np.allclose(out, [[58 / (341 / 640), 16 / (256 / 480), 282 / (341 / 640), 240 / (256 / 480)]])


def test_obb_corners_map_per_point_and_anisotropic_scale():
    m = ImageMeta((100, 200), (50, 400), (2.0, 0.5), (0, 0), (10, 4, 0, 0), (0, 0), (60, 410))
    corners = np.array([[[10, 4], [110, 4], [110, 29], [10, 29]]], dtype=np.float64)
    out = m.to_original(corners)
    assert out.shape == (1, 4, 2)
    assert np.array_equal(out[0], [[0, 0], [50, 0], [50, 50], [0, 50]])


def test_clip_clamps_hbb_and_rejects_obb():
    m = letterbox_meta()
    out = m.to_original(np.array([[-10, 70, 700, 600]], dtype=np.float64), clip=True)
    assert np.array_equal(out, [[0, 0, 640, 480]])
    with pytest.raises(NotImplementedError):
        m.to_original(np.zeros((1, 4, 2)), clip=True)


def test_dtypes_and_empty_and_invalid():
    m = letterbox_meta()
    assert m.to_original(np.zeros((2, 4), np.float32)).dtype == np.float32
    assert m.to_original(np.zeros((2, 4), np.float64)).dtype == np.float64
    assert m.to_original(np.zeros((2, 4), np.int64)).dtype == np.float32
    assert m.to_original(np.zeros((0, 4))).shape == (0, 4)
    assert m.to_original(np.zeros((0, 4, 2))).shape == (0, 4, 2)
    for bad in (np.zeros((3,)), np.zeros((2, 5)), np.zeros((2, 4, 3)), np.zeros((2, 2, 4))):
        with pytest.raises(ValueError):
            m.to_original(bad)
    for v in (np.nan, np.inf):
        with pytest.raises(ValueError):
            m.to_original(np.array([[0, 0, v, 1]]))
    boxes = np.array([[0, 80, 640, 560]], dtype=np.float64)
    before = boxes.copy()
    m.to_original(boxes)
    assert np.array_equal(boxes, before)


def test_to_input_inverts_to_original():
    m = letterbox_meta()
    b = np.array([[1.5, 2.5, 100.25, 200.75]])
    assert np.array_equal(m.to_original(m.to_input(b)), b)


def test_batch_uses_each_images_meta():
    a = letterbox_meta()
    b = ImageMeta((100, 100), (50, 50), (0.5, 0.5), (0, 0), (0, 0, 0, 0), (0, 0), (50, 50))
    batch = BatchMeta([a, b])
    assert len(batch) == 2 and batch[0] == a and batch[1] == b and list(batch) == [a, b]
    boxes = np.array([[0, 80, 640, 560], [0, 0, 50, 50]], dtype=np.float64)
    out = batch.to_original(boxes, image_index=[0, 1])
    assert np.array_equal(out, [[0, 0, 640, 480], [0, 0, 100, 100]])
    out = batch.to_original(boxes[::-1], image_index=[1, 0])
    assert np.array_equal(out, [[0, 0, 100, 100], [0, 0, 640, 480]])


def test_batch_index_rules():
    a = letterbox_meta()
    batch = BatchMeta([a, a])
    boxes = np.zeros((2, 4))
    with pytest.raises(ValueError, match="image_index"):
        batch.to_original(boxes)
    with pytest.raises(ValueError):
        batch.to_original(boxes, image_index=[0, 2])
    with pytest.raises(ValueError):
        batch.to_original(boxes, image_index=[0, -1])
    with pytest.raises(ValueError):
        batch.to_original(boxes, image_index=[0.0, 1.0])
    with pytest.raises(ValueError):
        batch.to_original(boxes, image_index=[0])
    single = BatchMeta([a])
    assert single.to_original(boxes).shape == (2, 4)
    assert single.to_input(boxes).shape == (2, 4)


def test_batch_to_input_with_index():
    a = letterbox_meta()
    b = ImageMeta((100, 100), (50, 50), (0.5, 0.5), (0, 0), (5, 0, 0, 0), (0, 0), (50, 55))
    batch = BatchMeta([a, b])
    out = batch.to_input(np.array([[0, 0, 100, 100], [0, 0, 100, 100]], dtype=np.float64), image_index=[0, 1])
    assert np.array_equal(out, [[0, 80, 100, 180], [5, 0, 55, 50]])


def test_empty_batch_with_index():
    batch = BatchMeta([letterbox_meta()])
    out = batch.to_original(np.zeros((0, 4)), image_index=np.zeros(0, dtype=np.int64))
    assert out.shape == (0, 4)


def test_dict_round_trips_through_json():
    a = letterbox_meta()
    assert ImageMeta.from_dict(json.loads(json.dumps(a.to_dict()))) == a
    batch = BatchMeta([a, a])
    again = BatchMeta.from_dict(json.loads(json.dumps(batch.to_dict())))
    assert again == batch and len(again) == 2


def test_batch_clip_uses_each_images_original_shape():
    a = letterbox_meta()  # original 480 x 640
    b = ImageMeta((100, 200), (100, 200), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (100, 200))
    batch = BatchMeta([a, b])
    boxes = np.array([[-5, 70, 900, 900], [-5, -5, 900, 900]], dtype=np.float64)
    out = batch.to_original(boxes, image_index=[0, 1], clip=True)
    assert np.array_equal(out, [[0, 0, 640, 480], [0, 0, 200, 100]])
    with pytest.raises(NotImplementedError):
        batch.to_original(np.zeros((1, 4, 2)), image_index=[0], clip=True)
