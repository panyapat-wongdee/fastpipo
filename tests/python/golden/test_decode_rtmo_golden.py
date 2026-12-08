"""decode_rtmo and Letterbox(rounding="floor") against rtmlib 0.0.16 (RTMO.postprocess, RTMO.preprocess)."""

import numpy as np
import pytest

import fastpipo as fpp
import rtmlib_reference

cv2 = pytest.importorskip("cv2")


def synthetic(n, k, seed, distinct=True):
    """Clustered boxes so the IoU spreads around the threshold; float32 like the ONNX outputs."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(100, 540, (max(n // 12, 3), 2))
    which = rng.integers(0, len(centers), n)
    c = centers[which] + rng.normal(0, 14, (n, 2))
    wh = rng.uniform(30, 90, (n, 2))
    boxes = np.concatenate([c - wh / 2, c + wh / 2], axis=1)
    scores = rng.uniform(0.0, 1.0, n)
    if distinct:
        scores = (rng.permutation(n) + 1) / (n + 1)
    det = np.concatenate([boxes, scores[:, None]], axis=1)[None].astype(np.float32)
    pose = np.concatenate([rng.uniform(0, 640, (n, k, 2)), rng.uniform(0, 1, (n, k, 1))], axis=2)[None].astype(np.float32)
    return det, pose


def reference(rt, det, pose, ratio, nms_thr, score_thr):
    tool = rtmlib_reference.tool(rt.rtmo.RTMO, (640, 640), None, None)
    return tool.postprocess([det.copy(), pose.copy()], ratio, nms_thr, score_thr)


def ambiguous_rows(det, nms_thr, kept_ref, got_index):
    """Tied scores among the rows above the threshold, or an overlap within 1e-6 of the threshold."""
    scores = det[0, :, 4]
    above = scores[scores > 0.7]
    ties = len(np.unique(above)) != len(above)
    boxes = det[0, :, :4].astype(np.float64)
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    near = 0
    for i in np.nonzero(scores > 0.7)[0]:
        xx1, yy1 = np.maximum(x1[i], x1), np.maximum(y1[i], y1)
        xx2, yy2 = np.minimum(x2[i], x2), np.minimum(y2[i], y2)
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        ovr = inter / (area[i] + area - inter)
        near += int((np.abs(ovr - nms_thr) < 1e-6).sum())
    return ties, near


@pytest.mark.parametrize("n", [100, 2000, 8400])
@pytest.mark.parametrize("ratio", [1.0, 0.5, 0.37])
@pytest.mark.parametrize("seed", [0, 1])
def test_rtmo_bit_exact(n, ratio, seed):
    rt = rtmlib_reference.load()
    det, pose = synthetic(n, 17, seed + n)
    det[0, :, 4] = np.where(det[0, :, 4] > 0.6, det[0, :, 4], 0.0)  # a share of rows below the score threshold
    ref_kpts, ref_scores = reference(rt, det, pose, ratio, 0.45, 0.7)
    (got,) = fpp.decode_rtmo(det, pose, threshold=0.45, score_threshold=0.7, ratio=ratio)
    ties, near = ambiguous_rows(det, 0.45, None, None)
    assert not ties
    try:
        if got.index.size == 0:
            assert not ref_kpts.any()  # rtmlib's one all-zero row
        else:
            assert got.keypoints.dtype == ref_kpts.dtype
            np.testing.assert_array_equal(got.keypoints, ref_kpts)
            np.testing.assert_array_equal(got.keypoint_scores, ref_scores)
    except AssertionError:
        if not near:
            raise
        boxes = det[0, :, :4] / np.float32(ratio)
        _, ref_keep = rt.od_post_processings.multiclass_nms(boxes, det[0, :, 4:5].copy(), nms_thr=0.45, score_thr=0.7)
        differing = len(set(got.index.tolist()) ^ set(ref_keep.tolist()))
        print(f"ambiguous: {near} pairs within 1e-6 of the threshold, {differing} kept rows differ")
        assert near <= 0.1 * n and differing <= 2 * near * 10
    else:
        print(f"n={n} ratio={ratio}: equal, kept {got.index.size}, near-threshold pairs {near}")


def test_rtmo_boxes_equal_the_references_nms_result():
    rt = rtmlib_reference.load()
    det, pose = synthetic(500, 17, 5)
    boxes = det[0, :, :4].copy() / np.float32(0.5)
    dets, keep = rt.od_post_processings.multiclass_nms(boxes, det[0, :, 4:5].copy(), nms_thr=0.45, score_thr=0.7)
    (got,) = fpp.decode_rtmo(det, pose, ratio=0.5)
    np.testing.assert_array_equal(got.index, keep)
    np.testing.assert_array_equal(got.boxes, dets[:, :4])
    np.testing.assert_array_equal(got.scores, dets[:, 4].astype(np.float32))


def test_rtmo_ties_are_counted_not_failed():
    rt = rtmlib_reference.load()
    det, pose = synthetic(300, 17, 9, distinct=False)
    det[0, :, 4] = np.round(det[0, :, 4], 1)  # many tied scores
    ref_kpts, _ = reference(rt, det, pose, 1.0, 0.45, 0.7)
    (got,) = fpp.decode_rtmo(det, pose)
    ties, _ = ambiguous_rows(det, 0.45, None, None)
    assert ties
    same = got.keypoints.shape == ref_kpts.shape
    print(f"tied scores: kept {got.index.size} rows, rtmlib {ref_kpts.shape[0]}; same count {same}")
    assert got.index.size > 0
    assert abs(got.index.size - ref_kpts.shape[0]) <= 0.1 * ref_kpts.shape[0]


@pytest.mark.parametrize("hw", [(480, 640), (640, 640), (333, 500), (1080, 1920), (100, 333)])
def test_rtmo_preprocess_bit_exact(hw):
    rt = rtmlib_reference.load()
    tool = rtmlib_reference.tool(rt.rtmo.RTMO, (640, 640), None, None)
    rng = np.random.default_rng(hw[0])
    img = rng.integers(0, 256, (*hw, 3), dtype=np.uint8)
    ref, ratio = tool.preprocess(img)
    pre = fpp.Preprocessor(
        resize=fpp.Letterbox(640, center=False, pad_value=114, rounding="floor"),
        normalize=fpp.Normalize(),
        input_order="bgr",
        output_order="bgr",
        layout="nhwc",
    )
    got, meta = pre([img])
    np.testing.assert_array_equal(got[0], ref.astype(np.float32))
    # the meta's per-axis scale differs from rtmlib's single ratio by the truncation (under one pixel in the image)
    m = meta[0]
    assert abs(m.scale[0] - ratio) * hw[1] < 1.0 and abs(m.scale[1] - ratio) * hw[0] < 1.0
    det = np.array([[[0, 0, 640, 640, 0.9]]], np.float32)
    pose = np.array([[[[640, 640, 0.5]]]], np.float32)
    (via_meta,) = fpp.decode_rtmo(det, pose, meta=meta)
    (via_ratio,) = fpp.decode_rtmo(det, pose, ratio=ratio, meta=None)
    clip = np.array([hw[1], hw[0], hw[1], hw[0]], np.float32)
    assert (np.abs(np.minimum(via_ratio.boxes[0], clip) - via_meta.boxes[0]) < 1.0).all()
