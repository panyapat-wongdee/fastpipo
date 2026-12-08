"""decode_vitpose against transformers 5.26 (VitPoseImageProcessor.keypoints_from_heatmaps) and rtmlib 0.0.16 (ViTPose.postprocess)."""

import warnings

import numpy as np
import pytest

import fastpipo as fpp
import rtmlib_reference
from test_top_down_crop_golden import make_boxes

cv2 = pytest.importorskip("cv2")

IN_HW = (256, 192)


def synthetic(n, k, h, w, seed):
    """Blobs plus noise; some dead (non-positive), flat, zero and corner-peaked maps."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(0, w - 1, (n, k, 1, 1)), rng.uniform(0, h - 1, (n, k, 1, 1))
    sig = rng.uniform(1.5, 4.0, (n, k, 1, 1))
    maps = np.exp(-0.5 * (((xx - cx) / sig) ** 2 + ((yy - cy) / sig) ** 2)) * rng.uniform(0.2, 1.0, (n, k, 1, 1))
    maps = (maps + rng.normal(0, 0.004, maps.shape)).astype(np.float32)
    kind = rng.integers(0, 10, (n, k))
    maps[kind == 0] = -np.abs(maps[kind == 0])  # score <= 0
    maps[kind == 1] = 0.0
    maps[kind == 2] = 0.37  # flat
    corner = kind == 3
    maps[corner] = 0.0
    maps[corner, 0, 0] = 1.0
    corner = kind == 4
    maps[corner] = 0.0
    maps[corner, -1, -1] = 0.9
    edge = kind == 5
    maps[edge] = 0.0
    maps[edge, h // 2, 0] = 0.8
    return maps


@pytest.fixture(scope="module")
def tv():
    pytest.importorskip("scipy")
    pytest.importorskip("transformers")
    from transformers import VitPoseImageProcessor

    return VitPoseImageProcessor()


def xywh(kind, n):
    b = make_boxes(kind, n=n)
    b[:, 2:] -= b[:, :2]
    return b


@pytest.mark.parametrize("k,h,w", [(17, 64, 48), (133, 96, 72), (3, 5, 7)])
@pytest.mark.parametrize("variant", ["f32", "f64"])
def test_transformers_vitpose(tv, k, h, w, variant):
    n = 8
    boxes = xywh("inside", n)
    boxes = boxes.astype(np.float32) if variant == "f32" else boxes
    meta = fpp.TopDownMeta.from_boxes(boxes, input_size=IN_HW, rule="transformers", box_format="xywh")
    maps = synthetic(n, k, h, w, seed=k + h)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = fpp.decode_vitpose(maps, meta)
    for i in range(n):
        ref_k, ref_s = tv.keypoints_from_heatmaps(maps[i : i + 1], meta.centers[i : i + 1], meta.scales[i : i + 1], kernel=11)
        assert got.keypoints.dtype == ref_k.dtype and got.scores.dtype == ref_s.dtype
        np.testing.assert_array_equal(got.keypoints[i], ref_k[0], err_msg=f"row {i}")
        np.testing.assert_array_equal(got.scores[i], ref_s[0, :, 0], err_msg=f"row {i}")


def test_transformers_called_with_several_boxes_differs_only_in_wrapped_rows(tv):
    """transformers' batch call lets the -1 keypoints of a row read the previous row's maps: those rows are reported."""
    n, k, h, w = 6, 17, 64, 48
    meta = fpp.TopDownMeta.from_boxes(xywh("inside", n), input_size=IN_HW, rule="transformers", box_format="xywh")
    maps = synthetic(n, k, h, w, seed=11)
    got = fpp.decode_vitpose(maps, meta)
    ref_k, ref_s = tv.keypoints_from_heatmaps(maps, meta.centers, meta.scales, kernel=11)
    np.testing.assert_array_equal(got.scores, ref_s[..., 0])
    differ = np.any(got.keypoints != ref_k, axis=-1)
    minus_one = ref_s[..., 0] <= 0
    assert not (differ & ~minus_one).any(), "only keypoints at -1 may differ"
    print(f"transformers batch call: {int(differ.sum())} of {int(minus_one.sum())} wrapped (-1) keypoints differ from the per-row rule")


@pytest.mark.parametrize("k,h,w", [(17, 64, 48), (133, 96, 72)])
@pytest.mark.parametrize("threshold", [0.0, 0.3])
def test_rtmlib_vitpose(k, h, w, threshold):
    rt = rtmlib_reference.load()
    n = 8
    meta = fpp.TopDownMeta.from_boxes(make_boxes("inside", n=n).astype(np.float32), input_size=IN_HW, rule="rtmlib")
    tool = rtmlib_reference.tool(rt.vitpose.ViTPose, (IN_HW[1], IN_HW[0]))
    maps = synthetic(n, k, h, w, seed=k)
    got = fpp.decode_vitpose(maps, meta, score_threshold=threshold)
    for i in range(n):
        ref_k, ref_s = tool.postprocess([maps[i : i + 1].copy()], meta.centers[i], meta.scales[i], score_threshold=threshold, dark_kernel=11)
        assert got.keypoints.dtype == ref_k.dtype and got.scores.dtype == ref_s.dtype
        np.testing.assert_array_equal(got.keypoints[i], ref_k[0], err_msg=f"row {i}")
        np.testing.assert_array_equal(got.scores[i], ref_s[0], err_msg=f"row {i}")


@pytest.mark.parametrize("rule", ["transformers", "rtmlib"])
def test_vitpose_flat_and_border(rule, tv):
    n, k, h, w = 4, 6, 32, 24
    maps = np.zeros((n, k, h, w), np.float32)
    maps[:, 0] = 0.5  # flat
    maps[:, 1, 0, 0] = 1.0  # top-left corner
    maps[:, 2, -1, -1] = 1.0  # bottom-right corner
    maps[:, 3, 0, w // 2] = 1.0  # top edge
    maps[:, 4, h // 2, -1] = 1.0  # right edge
    # maps[:, 5] stays zero: location -1
    boxes = make_boxes("inside", n=n)
    if rule == "transformers":
        xywh_boxes = boxes.copy()
        xywh_boxes[:, 2:] -= xywh_boxes[:, :2]
        meta = fpp.TopDownMeta.from_boxes(xywh_boxes, input_size=IN_HW, rule=rule, box_format="xywh")
    else:
        meta = fpp.TopDownMeta.from_boxes(boxes, input_size=IN_HW, rule=rule)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = fpp.decode_vitpose(maps, meta)
    for i in range(n):
        if rule == "transformers":
            ref_k, ref_s = tv.keypoints_from_heatmaps(maps[i : i + 1], meta.centers[i : i + 1], meta.scales[i : i + 1], kernel=11)
            ref_k, ref_s = ref_k[0], ref_s[0, :, 0]
        else:
            tool = rtmlib_reference.tool(rtmlib_reference.load().vitpose.ViTPose, (IN_HW[1], IN_HW[0]))
            ref_k, ref_s = tool.postprocess([maps[i : i + 1].copy()], meta.centers[i], meta.scales[i])
            ref_k, ref_s = ref_k[0], ref_s[0]
        np.testing.assert_array_equal(got.keypoints[i], ref_k)
        np.testing.assert_array_equal(got.scores[i], ref_s)
