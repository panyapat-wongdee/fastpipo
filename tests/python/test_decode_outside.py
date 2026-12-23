"""`outside=` of the mask decoders: the fill for the part of the image a ResizeCrop cut off."""

import numpy as np
import pytest

import fastpipo as fpp


def crop_meta(orig, resized, out, crop, pad=(0, 0, 0, 0), scale=None):
    sc = scale or (resized[1] / orig[1], resized[0] / orig[0])
    return fpp.ImageMeta(orig, resized, sc, crop, pad, (0, 0), out)


# orig (4, 8), scale 1, model input (4, 4), crop x = 2: the visible part is columns [2, 6)
M1 = crop_meta((4, 8), (4, 8), (4, 4), (2, 0))


def ramp(n=1, h=4, w=4):
    return np.arange(n * h * w, dtype=np.float32).reshape(n, h, w) - 7.5


def test_none_still_raises_and_names_outside():
    with pytest.raises(ValueError, match=r"outside="):
        fpp.resize_masks(ramp(), M1, threshold=0.0)
    with pytest.raises(ValueError, match=r"outside="):
        fpp.semantic_masks(ramp(2), M1)
    with pytest.raises(ValueError, match=r"outside="):
        fpp.masks_from_prototypes(np.ones((1, 4, 4), np.float32), np.ones((1, 1), np.float32), np.zeros((1, 4)), M1)


@pytest.mark.parametrize("fill", [False, True])
def test_resize_masks_fills_the_cut_off_columns(fill):
    x = ramp()
    got = fpp.resize_masks(x, M1, threshold=0.0, outside=fill)
    assert got.shape == (1, 4, 8) and got.dtype == np.bool_
    want = np.full((1, 4, 8), fill)
    want[:, :, 2:6] = x > 0.0
    assert np.array_equal(got, want)
    crop = fpp.resize_masks(x, M1, threshold=0.0, outside=fill, output="crop")
    assert np.array_equal(crop.to_dense(), want)


def test_resize_masks_scaled_crop_uses_the_visible_rectangle():
    # orig (8, 16), scale 0.5, input (4, 4), crop x = 2: visible columns [4, 12), rows [0, 8)
    m = crop_meta((8, 16), (4, 8), (4, 4), (2, 0))
    x = ramp()
    got = fpp.resize_masks(x, m, threshold=0.0, mode="nearest", outside=True)
    want = np.ones((1, 8, 16), bool)
    want[:, :, 4:12] = np.repeat(np.repeat(x > 0.0, 2, axis=1), 2, axis=2)
    assert np.array_equal(got, want)


def test_crop_touching_the_border_and_padding():
    m = crop_meta((4, 8), (4, 8), (4, 4), (4, 0))  # visible columns [4, 8)
    got = fpp.resize_masks(ramp(), m, threshold=0.0, outside=True)
    want = np.ones((1, 4, 8), bool)
    want[:, :, 4:8] = ramp() > 0.0
    assert np.array_equal(got, want)
    # padding below and above the valid rows: model input (6, 4), top pad 1, bottom pad 1
    mp = crop_meta((4, 8), (4, 8), (6, 4), (2, 0), pad=(0, 1, 0, 1))
    x = ramp(1, 6, 4)
    got = fpp.resize_masks(x, mp, threshold=0.0, outside=False)
    want = np.zeros((1, 4, 8), bool)
    want[:, :, 2:6] = x[:, 1:5] > 0.0
    assert np.array_equal(got, want)


def test_outside_degenerate_rect():
    # visible width 4 / 100 px rounds to nothing: every pixel is the fill
    m = crop_meta((4, 8), (4, 800), (4, 4), (2, 0), scale=(100.0, 1.0))
    for fill in (False, True):
        got = fpp.resize_masks(ramp(2), m, threshold=0.0, outside=fill)
        assert got.shape == (2, 4, 8) and (got == fill).all()
        crop = fpp.resize_masks(ramp(2), m, threshold=0.0, outside=fill, output="crop")
        assert np.array_equal(crop.to_dense(), got)
    lab = fpp.semantic_masks(ramp(3), m, outside=-1)
    assert lab.shape == (4, 8) and (lab == -1).all()


@pytest.mark.parametrize("label", [255, -1, 0])
def test_semantic_masks_multi_class_label_fill(label):
    x = np.stack([np.zeros((4, 4), np.float32), np.ones((4, 4), np.float32)])
    got = fpp.semantic_masks(x, M1, outside=label)
    assert got.dtype == np.int32 and got.shape == (4, 8)
    want = np.full((4, 8), label, np.int32)
    want[:, 2:6] = 1
    assert np.array_equal(got, want)
    assert np.array_equal(fpp.semantic_masks(x, M1, outside=np.int16(label)), want)


def test_semantic_masks_single_channel_bool_fill():
    x = ramp()
    got = fpp.semantic_masks(x, M1, threshold=0.0, outside=True)
    want = np.ones((4, 8), bool)
    want[:, 2:6] = x[0] > 0.0
    assert np.array_equal(got, want)


def test_semantic_masks_batch_with_a_crop_meta():
    x = np.stack([ramp(2), ramp(2)])
    got = fpp.semantic_masks(x, fpp.BatchMeta([M1, M1]), outside=9)
    assert len(got) == 2 and all((g[:, :2] == 9).all() for g in got)


def test_crop_zero_accepts_outside_without_effect():
    m = crop_meta((4, 4), (4, 4), (4, 4), (0, 0))
    x = ramp()
    assert np.array_equal(
        fpp.resize_masks(x, m, threshold=0.0, outside=True), fpp.resize_masks(x, m, threshold=0.0)
    )
    two = np.concatenate([x, -x])
    assert np.array_equal(fpp.semantic_masks(two, m, outside=255), fpp.semantic_masks(two, m))
    assert np.array_equal(
        fpp.semantic_masks(x, m, threshold=0.0, outside=True), fpp.semantic_masks(x, m, threshold=0.0)
    )


def test_direct_chain_with_a_crop_raises():
    with pytest.raises(ValueError, match="direct"):
        fpp.resize_masks(ramp(), M1, threshold=0.0, chain="direct", outside=True)
    with pytest.raises(ValueError, match="direct"):
        fpp.semantic_masks(ramp(2), M1, chain="direct", outside=1)


@pytest.mark.parametrize("bad", [1, 0, 2.0, "yes", np.int32(1)])
def test_bool_form_rejects_other_types(bad):
    with pytest.raises(TypeError, match="outside"):
        fpp.resize_masks(ramp(), M1, threshold=0.0, outside=bad)
    with pytest.raises(TypeError, match="outside"):
        fpp.semantic_masks(ramp(), M1, threshold=0.0, outside=bad)


@pytest.mark.parametrize("bad", [True, np.bool_(False), 2.0, "1", 1.5])
def test_label_form_rejects_other_types(bad):
    x = np.zeros((2, 4, 4), np.float32)
    with pytest.raises(TypeError, match="outside"):
        fpp.semantic_masks(x, M1, outside=bad)


@pytest.mark.parametrize("bad", [2**31, -(2**31) - 1])
def test_label_outside_int32_raises_value_error(bad):
    with pytest.raises(ValueError, match="int32"):
        fpp.semantic_masks(np.zeros((2, 4, 4), np.float32), M1, outside=bad)
    assert fpp.semantic_masks(np.zeros((2, 4, 4), np.float32), M1, outside=2**31 - 1)[0, 0] == 2**31 - 1


def test_a_crop_that_does_not_fit_the_resized_image_raises():
    m = crop_meta((4, 8), (4, 8), (4, 4), (6, 0))  # 6 + 4 > 8
    with pytest.raises(ValueError, match="crop"):
        fpp.resize_masks(ramp(), m, threshold=0.0, outside=True)


def test_prototypes_fill_only_inside_the_boxes():
    # orig (8, 16), scale 1, input (8, 8), crop x = 4: visible columns [4, 12)
    m = crop_meta((8, 16), (8, 16), (8, 8), (4, 0))
    protos = np.ones((1, 4, 4), np.float32)
    coef = np.ones((2, 1), np.float32)
    boxes = np.array([[2, 1, 10, 6], [12, 0, 16, 4]], np.float32)
    got_t = fpp.masks_from_prototypes(protos, coef, boxes, m, outside=True)
    got_f = fpp.masks_from_prototypes(protos, coef, boxes, m, outside=False)
    in0 = np.zeros((8, 16), bool)
    in0[1:6, 2:10] = True
    in1 = np.zeros((8, 16), bool)
    in1[0:4, 12:16] = True
    rect = np.zeros((8, 16), bool)
    rect[:, 4:12] = True
    assert np.array_equal(got_t, np.stack([in0, in1]))  # fill True, decode True everywhere
    assert np.array_equal(got_f, np.stack([in0 & rect, in1 & rect]))
    crop = fpp.masks_from_prototypes(protos, coef, boxes, m, outside=True, output="crop")
    assert np.array_equal(crop.to_dense(), got_t)


def test_direct_chain_with_a_crop_names_the_chain_before_outside():
    with pytest.raises(ValueError, match="direct") as e:
        fpp.resize_masks(ramp(), M1, threshold=0.0, chain="direct")
    assert "needs outside" not in str(e.value)
    with pytest.raises(ValueError, match="direct"):
        fpp.semantic_masks(ramp(2), M1, chain="direct")


def test_thresholds_beyond_the_float_range_behave_as_infinity():
    x = ramp()
    for out in ("dense", "crop"):
        hi = fpp.resize_masks(x, M1, threshold=1e39, outside=False, output=out)
        lo = fpp.resize_masks(x, M1, threshold=-1e39, outside=False, output=out)
        hi = hi.to_dense() if out == "crop" else hi
        lo = lo.to_dense() if out == "crop" else lo
        assert not hi.any()
        assert lo[:, :, 2:6].all() and not lo[:, :, :2].any()


# `ResizeCrop(4, 4)` of a 4 x 5 image: one column is cut off, and the crop offset round(0.5) is 0
ONE_COLUMN = fpp.ImageMeta((4, 5), (4, 5), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (4, 4))


def test_a_crop_at_offset_zero_is_a_crop():
    pytest.importorskip("cv2")
    pre = fpp.Preprocessor(resize=fpp.ResizeCrop(4, 4), normalize="none", input_order="rgb", output_order="rgb")
    _, meta = pre([np.zeros((4, 5, 3), np.uint8)])
    assert meta[0] == ONE_COLUMN


@pytest.mark.parametrize("fill", [False, True])
def test_a_crop_at_offset_zero_fills_the_cut_off_column(fill):
    x = ramp()
    want = np.full((1, 4, 5), fill)
    want[:, :, :4] = x > 0.0
    for output in ("dense", "crop"):
        got = fpp.resize_masks(x, ONE_COLUMN, threshold=0.0, outside=fill, output=output)
        assert np.array_equal(got if output == "dense" else got.to_dense(), want)
    boxes = np.array([[0, 0, 5, 4]], np.float32)
    got = fpp.masks_from_prototypes(x, np.ones((1, 1), np.float32), boxes, ONE_COLUMN, outside=fill)
    assert np.array_equal(got, want)
    labels = fpp.semantic_masks(np.concatenate([x, -x]), ONE_COLUMN, outside=9)
    assert np.array_equal(labels[:, :4], (-x > x)[0]) and (labels[:, 4] == 9).all()


def test_a_crop_at_offset_zero_needs_outside_and_has_no_direct_chain():
    with pytest.raises(ValueError, match="needs outside="):
        fpp.resize_masks(ramp(), ONE_COLUMN, threshold=0.0)
    with pytest.raises(ValueError, match="no crop rule"):
        fpp.semantic_masks(ramp(2), ONE_COLUMN, chain="direct", outside=9)
