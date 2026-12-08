"""Native cases for decode_vitpose (no reference library; cv2 builds the rtmlib matrices and blurs for the rtmlib rule)."""

import sys
import warnings

import numpy as np
import pytest

import fastpipo as fpp

cv2 = pytest.importorskip("cv2")

BOXES = np.array([[50.0, 40.0, 150.0, 200.0], [10.0, 10.0, 90.0, 60.0], [200.0, 100.0, 300.0, 260.0]])
IN_HW = (256, 192)
RULES = ["rtmlib", "transformers"]


def make_meta(rule, boxes=BOXES):
    return fpp.TopDownMeta.from_boxes(boxes, input_size=IN_HW, rule=rule, box_format="xyxy")


def blobs(n=3, k=4, h=64, w=48, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(5, w - 5, (n, k, 1, 1)), rng.uniform(5, h - 5, (n, k, 1, 1))
    maps = np.exp(-0.5 * (((xx - cx) / 2.5) ** 2 + ((yy - cy) / 2.5) ** 2)) * rng.uniform(0.4, 1.0, (n, k, 1, 1))
    return (maps + rng.normal(0, 0.003, maps.shape)).astype(np.float32), cx[..., 0, 0], cy[..., 0, 0]


@pytest.mark.parametrize("rule", RULES)
def test_peak_position_maps_back(rule):
    maps, cx, cy = blobs()
    meta = make_meta(rule)
    r = fpp.decode_vitpose(maps, meta)
    assert isinstance(r, fpp.PoseResult)
    assert r.keypoints.shape == (3, 4, 2) and r.scores.shape == (3, 4) and r.scores.dtype == np.float32
    assert r.keypoints.dtype == (np.float32 if rule == "transformers" else np.float64)
    h, w = maps.shape[2:]
    scale = meta.scales.astype(np.float64) * (200.0 if rule == "transformers" else 1.0)
    want_x = cx / (w - 1) * scale[:, None, 0] + meta.centers[:, None, 0] - scale[:, None, 0] / 2
    want_y = cy / (h - 1) * scale[:, None, 1] + meta.centers[:, None, 1] - scale[:, None, 1] / 2
    # DARK moves the integer peak toward the true sub-pixel center: within a fraction of a heatmap pixel
    tol = 0.5 * scale[:, None, 0] / (w - 1)
    assert (np.abs(r.keypoints[..., 0] - want_x) < tol * 1.5).all()
    assert (np.abs(r.keypoints[..., 1] - want_y) < 0.5 * scale[:, None, 1] / (h - 1) * 1.5).all()


@pytest.mark.parametrize("rule", RULES)
def test_validation(rule):
    maps, _, _ = blobs()
    meta = make_meta(rule)
    with pytest.raises(ValueError):
        fpp.decode_vitpose(maps[:2], meta)  # N differs
    with pytest.raises(ValueError):
        fpp.decode_vitpose(maps[0], meta)  # 3-D
    with pytest.raises(ValueError):
        fpp.decode_vitpose(np.zeros((3, 4, 1, 48), np.float32), meta)  # H < 2: the maps back divide by H - 1
    with pytest.raises(ValueError):
        fpp.decode_vitpose(np.zeros((3, 4, 64, 1), np.float32), meta)
    with pytest.raises(ValueError):
        fpp.decode_vitpose(np.zeros((3, 0, 64, 48), np.float32), meta)
    bad = maps.copy()
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        fpp.decode_vitpose(bad, meta)
    for k in (0, 2, 10, -3):
        with pytest.raises(ValueError):
            fpp.decode_vitpose(maps, meta, kernel=k)
    with pytest.raises(TypeError):
        fpp.decode_vitpose(maps, meta, kernel=True)
    with pytest.raises(TypeError):
        fpp.decode_vitpose(maps, meta, kernel=3.0)
    with pytest.raises(TypeError):
        fpp.decode_vitpose(maps, "meta")
    with pytest.raises(TypeError):
        fpp.decode_vitpose(maps.astype(bool), meta)
    with pytest.raises(ValueError):
        fpp.decode_vitpose(maps, meta, score_threshold=float("nan"))
    with pytest.raises(TypeError):
        fpp.decode_vitpose(maps, meta, score_threshold="x")


def test_score_threshold_applies_to_the_rtmlib_rule_only():
    maps, _, _ = blobs()
    with pytest.raises(ValueError, match="rtmlib"):
        fpp.decode_vitpose(maps, make_meta("transformers"), score_threshold=0.5)
    fpp.decode_vitpose(maps, make_meta("transformers"), score_threshold=0.0)
    meta = make_meta("rtmlib")
    low = fpp.decode_vitpose(maps, meta, score_threshold=0.0)
    high = fpp.decode_vitpose(maps, meta, score_threshold=0.99)  # most maxima are below it: location -1
    assert not np.array_equal(low.keypoints, high.keypoints)
    np.testing.assert_array_equal(low.scores, high.scores)


@pytest.mark.parametrize("rule", RULES)
def test_empty(rule):
    empty = fpp.TopDownMeta.from_boxes([], input_size=IN_HW, rule=rule)
    r = fpp.decode_vitpose(np.zeros((0, 17, 64, 48), np.float32), empty)
    assert r.keypoints.shape == (0, 17, 2) and r.scores.shape == (0, 17)
    r = fpp.decode_vitpose([], empty)
    assert r.keypoints.shape[0] == 0


@pytest.mark.parametrize("rule", RULES)
def test_input_heatmaps_unchanged(rule):
    maps, _, _ = blobs()
    before = maps.copy()
    fpp.decode_vitpose(maps, make_meta(rule))
    np.testing.assert_array_equal(maps, before)  # rtmlib blurs, clips and logs its input in place; FastPiPo does not


@pytest.mark.parametrize("rule", RULES)
def test_result_does_not_depend_on_the_other_boxes(rule):
    """D4: the -1 wrap of occluded joints stays inside each row, so a row decodes the same alone or in a batch."""
    maps, _, _ = blobs()
    maps[1, 2] = 0.0  # location -1
    maps[2, 0] = -np.abs(maps[2, 0])
    meta = make_meta(rule)
    both = fpp.decode_vitpose(maps, meta)
    for i in range(3):
        one_meta = fpp.TopDownMeta(meta.centers[i : i + 1], meta.scales[i : i + 1], meta.matrices[i : i + 1], meta.input_size, meta.rule)
        one = fpp.decode_vitpose(maps[i : i + 1], one_meta)
        np.testing.assert_array_equal(one.keypoints[0], both.keypoints[i])
        np.testing.assert_array_equal(one.scores[0], both.scores[i])


@pytest.mark.parametrize("rule", RULES)
def test_flat_and_border_maps_do_not_warn(rule):
    maps, _, _ = blobs()
    maps[0, 0] = 0.5  # flat: only eps * I keeps the Hessian invertible
    maps[0, 1] = 0.0
    maps[1, 0] = 0.0
    maps[1, 0, 0, 0] = 1.0  # peak in the corner: edge padding
    maps[1, 1] = 0.0
    maps[1, 1, -1, -1] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = fpp.decode_vitpose(maps, make_meta(rule))
    assert np.isfinite(r.keypoints).all()


def test_float64_and_float16_heatmaps_become_float32():
    maps, _, _ = blobs()
    meta = make_meta("transformers")
    a = fpp.decode_vitpose(maps, meta)
    b = fpp.decode_vitpose(maps.astype(np.float64), meta)
    np.testing.assert_array_equal(a.keypoints, b.keypoints)
    c = fpp.decode_vitpose(maps.astype(np.float16), meta)
    assert c.scores.dtype == np.float32


def test_cv2_is_needed_by_the_rtmlib_rule_only(monkeypatch):
    maps, _, _ = blobs()
    tv, rt = make_meta("transformers"), make_meta("rtmlib")
    monkeypatch.setitem(sys.modules, "cv2", None)
    fpp.decode_vitpose(maps, tv)
    with pytest.raises(ImportError) as e:
        fpp.decode_vitpose(maps, rt)
    assert "opencv-python" in str(e.value) and "opencv-python-headless" in str(e.value)


def test_kernel_changes_the_blur():
    maps, _, _ = blobs()
    for rule in RULES:
        a = fpp.decode_vitpose(maps, make_meta(rule), kernel=3)
        b = fpp.decode_vitpose(maps, make_meta(rule), kernel=11)
        assert not np.array_equal(a.keypoints, b.keypoints)


@pytest.mark.parametrize("rule", RULES)
def test_kernel_has_an_upper_bound(rule):
    maps, _, _ = blobs()
    with pytest.raises(ValueError, match="kernel"):
        fpp.decode_vitpose(maps, make_meta(rule), kernel=100001)
