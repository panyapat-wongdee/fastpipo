"""fpp.oks_nms against mmpose 1.3.2 `oks_nms` (loaded from the pinned wheel, see mmpose_reference.py).

Criterion (docs/semantics.md, "v0.14 keypoint rules"): `keep` equal in order. A case whose instance has an
OKS within 1e-6 of the threshold against a queue member is ambiguous (the reference and the core may
round it differently) and is counted, not failed; at most 10 % of the cases may be ambiguous. Scores are
distinct except where a test says otherwise (NumPy's `argsort` is not stable on ties).
"""

import numpy as np
import pytest

import fastpipo as fpp

import mmpose_reference
import oks_cases

AMBIGUOUS = []
TOTAL = []


@pytest.fixture(scope="module")
def mm():
    return mmpose_reference.load()


def check(mm, kpts, scores, areas, threshold, sigmas=None, vis=None):
    db = mmpose_reference.to_kpts_db(kpts, scores, areas)
    want = np.asarray(mm.oks_nms(db, threshold, sigmas, vis), dtype=np.int64)
    got = fpp.oks_nms(kpts, scores, threshold=threshold, areas=areas, sigmas=sigmas, visibility_threshold=vis).keep
    TOTAL.append(1)
    if np.array_equal(got, want):
        return
    if oks_cases.ambiguous(mm, kpts, scores, areas, threshold, sigmas, vis, want, got):
        AMBIGUOUS.append(1)
        return
    pytest.fail(f"keep differs: got {got[:20].tolist()} want {want[:20].tolist()}")


@pytest.mark.parametrize("n", [50, 500, 2000])
@pytest.mark.parametrize("threshold", [0.5, 0.7, 0.9])
@pytest.mark.parametrize("vis", [None, 0.3])
def test_coco_17(mm, n, threshold, vis):
    kpts, scores, areas = oks_cases.cluster_case(n, 17, seed=n, vis=vis is not None)
    check(mm, kpts, scores, areas, threshold, vis=vis)


@pytest.mark.parametrize("n", [50, 500])
@pytest.mark.parametrize("vis", [None, 0.3])
def test_wholebody_133(mm, n, vis):
    kpts, scores, areas = oks_cases.cluster_case(n, 133, seed=n + 1, vis=vis is not None)
    sigmas = np.random.default_rng(n).uniform(0.02, 0.1, 133)
    check(mm, kpts, scores, areas, 0.7, sigmas=sigmas, vis=vis)


@pytest.mark.parametrize("kd", [np.float32, np.float64])
@pytest.mark.parametrize("sd", [np.float32, np.float64])
@pytest.mark.parametrize("ad", [np.float32, np.float64])
def test_oks_dtype_mix(mm, kd, sd, ad):
    # the usual input mix is float32 keypoints with float64 scores and areas; every combination equals mmpose
    kpts, scores, areas = oks_cases.cluster_case(300, 17, seed=7, vis=False)
    check(mm, kpts.astype(kd), scores.astype(sd), areas.astype(ad), 0.7)


def test_python_float_scores_and_areas(mm):
    kpts, scores, areas = oks_cases.cluster_case(200, 17, seed=9, vis=False)
    db = mmpose_reference.to_kpts_db(kpts, scores.tolist(), areas.tolist())  # Python floats
    want = np.asarray(mm.oks_nms(db, 0.7), dtype=np.int64)
    got = fpp.oks_nms(kpts, scores, threshold=0.7, areas=areas).keep
    assert np.array_equal(got, want)


def test_equal_scores_all_tied(mm):
    # all scores equal: where NumPy's argsort()[::-1] visits the descending index order (NumPy 2.x on this
    # machine, not 1.26), mmpose and the core agree
    kpts, _, areas = oks_cases.cluster_case(100, 17, seed=11, vis=False)
    scores = np.full(100, 0.5)
    if not np.array_equal(scores.argsort()[::-1], np.arange(100)[::-1]):
        pytest.skip("this NumPy's argsort does not visit tied scores in descending index order")
    db = mmpose_reference.to_kpts_db(kpts, scores, areas)
    want = np.asarray(mm.oks_nms(db, 0.7), dtype=np.int64)
    assert np.array_equal(fpp.oks_nms(kpts, scores, threshold=0.7, areas=areas).keep, want)


def test_default_areas_equal_cocometric_fallback(mm):
    kpts, scores, _ = oks_cases.cluster_case(200, 17, seed=13, vis=False)
    k64 = kpts.astype(np.float64)
    areas = (k64[..., 0].max(1) - k64[..., 0].min(1)) * (k64[..., 1].max(1) - k64[..., 1].min(1))
    db = mmpose_reference.to_kpts_db(kpts, scores, areas)
    want = np.asarray(mm.oks_nms(db, 0.7), dtype=np.int64)
    assert np.array_equal(fpp.oks_nms(kpts, scores, threshold=0.7).keep, want)


def test_ambiguous_share():
    if TOTAL:
        print(f"\noks_nms golden: {sum(AMBIGUOUS)} ambiguous of {sum(TOTAL)} cases")
        assert sum(AMBIGUOUS) <= 0.1 * sum(TOTAL)
