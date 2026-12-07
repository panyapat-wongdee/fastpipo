# v0.10 Consistent API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Settle every public-API convention that would break callers if changed after 1.0 (names, result layout, defaults, `merge_tiles`, `tile_grid`, validation, namespace, typing), as version 0.10.0.

**Architecture:** All changes are in the Python package (`python/fastpipo/`), plus a stub target in `CMakeLists.txt`. Shared validators move into a new private module `_checks.py`; shared type aliases into `_types.py`. One `Groups` layout (keeper first) is built where results are created (`_run_core`, `_run_core_obb`, `_mask_merge`), and every internal consumer reads that layout. The drop-ins call native internals with `native=False`, which skips the new strict checks so their reference behavior is unchanged.

**Tech Stack:** Python 3.10+, NumPy ≥ 1.26, nanobind 3.1 (`nanobind_add_stub`), scikit-build-core 1.1.2, pytest 9, hypothesis.

**Spec:** `.kiro/specs/v0.10-consistent-api/design.md` (section letters A–H below refer to it).

## Global Constraints

- Runtime dependency stays `numpy>=1.26`; no `typing_extensions`. No Python or nanobind headers in `include/` or `src/core/`. `-ffp-contract=off` stays.
- No golden value changes: the set of output rows and every box, score and class id stay bit-identical. A test adapts its comparison to a new convention (keeper in `groups`, `class_ids` None, row order), never its tolerance. If a value changes, stop and report.
- No deprecation aliases or shims for old names (decision log, 6 Dec 2026).
- Drop-ins (`fastpipo.sahi`, `fastpipo.supervision`, `fastpipo.ensemble_boxes`) keep their reference's public names, defaults, row order, dtypes, accepted values and errors. Their existing tests must pass unchanged except for imports of renamed private helpers.
- Reference pins do not change. English only in the repository. No weights, datasets, home paths, `secret/` or `semantic-review/` content committed.
- Never push, tag or release. Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`.
- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`; rebuild `python -m pip install -e . --no-build-isolation -q`; C++ `cmake --build build/cpp -j && ./build/cpp/tests/cpp/fastpipo_tests`; ASan `build/asan`. Full suite: `python -m pytest -q -p no:cacheprovider tests/python` (about 16 min, run in the background with `nohup`).
- Every task updates the callers it breaks in `python/`, `tests/python/` and `benchmarks/python/` (find them with `grep -rn '<old name>' python tests benchmarks`), so the suite is green after each task.

## Review Focus

- The SAHI drop-in (`Fast*Postprocess`, `fpp.sahi.greedy_nmm/nmm/nms`) reads `groups` to decide which keepers merged. After the keeper-first layout it must still give SAHI's `ObjectPrediction` list bit for bit (Task 2 runs `tests/python/golden/test_sahi_*` and `test_adapter_*`).
- `fastpipo.supervision.with_nms` must still return detections in input order after native supervision `nms` moves to score order (Task 3 adds `test_with_nms_keeps_input_order`).
- NumPy scalars and Python ints as thresholds (`np.float32(0.5)`, `1`, `0`) must be accepted; `True` must be rejected (Task 4 adds `test_threshold_accepts_numpy_and_int_scalars`).
- Empty input (`[]`, `(0, 4)`) must give `groups.indptr == [0]`, empty `keep`, and `class_ids is None` (or an empty int64 array when class ids were given) for every merge function and `merge_tiles` (Task 2 adds `test_empty_input_layout`).
- Oriented greedy NMM merges corners from `groups`; with the keeper in the group the merged corners and scores must be unchanged (Task 2 runs `tests/python/golden/test_obb_supervision_golden.py`).

---

### Task 1: Result classes (B4, B5, B6, G6)

**Files:**
- Modify: `python/fastpipo/_result.py`, `python/fastpipo/_masks.py:22`, `python/fastpipo/_classify.py:47`, `python/fastpipo/__init__.py`
- Test: `tests/python/test_v010_api.py` (new; later tasks add sections)

**Interfaces:**
- Produces: every dataclass in `_result.py` and `CropMasks` declared `@dataclass(frozen=True, eq=False)`. `ClassifyResult(probs, indices, scores)` with `_order` declared `field(init=False, repr=False)` and set by a classmethod `ClassifyResult._build(probs, indices, scores, order)`. `GreedyNmmResult` no longer exists. `Tiles`, `ImageMeta`, `Geometry` unchanged.

- [ ] **Step 1: Write the failing tests**

```python
def test_results_compare_by_identity():
    r = fpp.greedy_nmm([[0, 0, 1, 1]], [0.9])
    assert r == r and r != fpp.greedy_nmm([[0, 0, 1, 1]], [0.9])
    assert len({r, r.groups}) == 2
    cm = fpp.CropMasks.from_dense(np.ones((1, 2, 2), bool))
    assert cm == cm and hash(cm) == hash(cm)

def test_classify_order_is_private():
    r = fpp.classify(np.array([0.1, 0.7, 0.2]), activation="none", top_k=2)
    assert "_order" not in repr(r)
    assert [f.name for f in dataclasses.fields(r) if f.init] == ["probs", "indices", "scores"]
    assert r.above(0.15).indices.tolist() == [1, 2]

def test_greedy_nmm_result_alias_is_gone():
    assert not hasattr(fpp, "GreedyNmmResult") and "GreedyNmmResult" not in fpp.__all__
```


- [ ] **Step 2: Run them and see them fail** — `python -m pytest tests/python/test_v010_api.py -q` → 3 failures (ValueError on `==`, `_order` in repr, alias present).
- [ ] **Step 3: Implement.** `eq=False` on the listed classes; `_order` as above; remove the alias from `_result.py`, `__init__.py` and `__all__`. Move the field comments of every class in `_result.py` into the class docstring as an `Attributes:` list (G6); `Groups` gets the B1 rule text now (keeper first, `merged` meaning), which Task 2 makes true.
- [ ] **Step 4: Run** `python -m pytest tests/python/test_v010_api.py tests/python/test_classify.py tests/python/test_crop_masks.py -q` → all pass; then `grep -rn GreedyNmmResult python tests benchmarks` → no hits.
- [ ] **Step 5: Commit** `feat!: results compare by identity, private ClassifyResult order, drop GreedyNmmResult`

### Task 2: `Groups` with the keeper first, `class_ids` None (B1, B2)

**Files:**
- Modify: `python/fastpipo/_result.py` (helper), `python/fastpipo/_api.py:99-112` (`_empty_result`), `:182-219` (`_run_core_obb`), `:236-282` (`_run_core`), `python/fastpipo/_obb.py:64-93`, `python/fastpipo/_mask_merge.py` (`run_nms`, `run_greedy_nmm`), `python/fastpipo/_tiles.py:280-290`, `python/fastpipo/sahi.py:135-190`, `python/fastpipo/supervision.py:178-185`
- Test: `tests/python/test_v010_api.py`, existing tests that read `groups` or `class_ids`

**Interfaces:**
- Consumes: Task 1's `Groups` docstring.
- Produces: `_result.with_keeper(keep: np.ndarray, indptr: np.ndarray, indices: np.ndarray, merged: np.ndarray) -> Groups`. It takes the core's layout (other members only) and returns the public layout: `indptr + arange(K + 1)`, each row's keeper inserted first, `merged` True for the keeper. Every `MergeResult` built in the package uses the public layout; `MergeResult.class_ids` is `None` when the caller passed `class_ids=None`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("fn", [fpp.nms, fpp.greedy_nmm, fpp.nmm])
@pytest.mark.parametrize("semantics", ["sahi", "supervision"])
def test_keeper_is_first_member(fn, semantics):
    if fn is fpp.nmm and semantics == "supervision":
        pytest.skip("no supervision nmm")
    b, s = _three_boxes()          # two overlapping boxes and one apart, distinct scores
    r = fn(b, s, semantics=semantics)
    assert np.array_equal(r.groups.indices[r.groups.indptr[:-1]], r.keep)
    assert r.groups.merged[r.groups.indptr[:-1]].all()

def test_nms_suppressed_members_not_merged():
    r = fpp.nms(*_three_boxes())
    assert r.groups.indptr.tolist() == [0, 2, 3] and r.groups.merged.tolist() == [True, False, True]

def test_keeper_first_oriented_and_masks_and_tiles(): ...   # same assertion for (N, 4, 2) greedy_nmm, masks= nms,
                                                             # and merge_tiles(method="greedy_nmm")

def test_class_ids_none_without_input():
    assert fpp.greedy_nmm(*_three_boxes()).class_ids is None
    assert fpp.greedy_nmm(*_three_boxes(), class_ids=[0, 0, 1]).class_ids.dtype == np.int64

def test_empty_input_layout():
    for fn in (fpp.nms, fpp.greedy_nmm, fpp.nmm):
        r = fn([], [])
        assert r.groups.indptr.tolist() == [0] and r.keep.size == 0 and r.class_ids is None
```

- [ ] **Step 2: Run** `python -m pytest tests/python/test_v010_api.py -q -k "keeper or class_ids or empty"` → fail.
- [ ] **Step 3: Implement `with_keeper` and use it in `_run_core`, `_run_core_obb` and `_mask_merge`.** Adapt the consumers to the public layout: `_obb.merge_groups` (a row merged when its size is > 1), `_tiles` (re-indexes `indices` through `idx` as today), `sahi.py` (`has_merge` from the `merged` sums minus the keeper; `class_ids` there is always given), `supervision.py:181` (`np.diff(indptr) > 1`). `_empty_result` gets a `with_class: bool` argument.
- [ ] **Step 4: Run** the new tests, then `python -m pytest -q tests/python/golden/test_sahi* tests/python/golden/test_adapter* tests/python/golden/test_obb_supervision_golden.py tests/python/golden/test_merge_tiles_methods.py tests/python/test_greedy_nmm_cases.py tests/python/test_nmm_cases.py tests/python/test_nms_cases.py tests/python/test_obb_cases.py tests/python/test_mask_merge_cases.py tests/python/test_merge_tiles.py tests/python/property` → all pass. Fix tests that read the old layout by changing what they compare (for example drop the first member of each row before comparing with a reference's member list), not by changing values.
- [ ] **Step 5: Timing check.** `python benchmarks/python/bench_postprocess.py` level 1 and 2 at 5k and 20k boxes before (on `HEAD~`) and after; the median must stay within run-to-run noise (report both numbers in the commit message body). If it does not, move the keeper insertion into the core's output stage in `src/core/merge.cpp` (left to the builder by the spec).
- [ ] **Step 6: Commit** `feat!: Groups lists the keeper first; class_ids is None without input`

### Task 3: `nms` returns `MergeResult`; row-order rules (B3, B7)

**Files:**
- Modify: `python/fastpipo/_api.py:415-471`, `python/fastpipo/_mask_merge.py` (`run_nms` order), `python/fastpipo/_soft_nms.py` (ensemble_boxes `keep`), `python/fastpipo/supervision.py:137-153`, `python/fastpipo/__init__.py`, `python/fastpipo/_result.py` (order docs on each class)
- Test: `tests/python/test_v010_api.py`, callers of `fpp.nms(...)` that index its return value

**Interfaces:**
- Produces: `nms(boxes, scores, class_ids=None, *, threshold=..., metric=None, class_agnostic=False, semantics=None, masks=None) -> MergeResult`. `nms_result` no longer exists. Helper `_api._nms_order(b, s, c, class_agnostic) -> np.ndarray` (int64 permutation of kept rows) implementing the `nms` rule of B3: `np.lexsort` with keys (input index, y2, x2, y1, x1, class id, -score) for the class-aware case, without the class key when class-agnostic; for oriented boxes x1..y2 are the envelope, as in "Differences from supervision".

- [ ] **Step 1: Write the failing tests**

```python
def test_nms_returns_merge_result():
    r = fpp.nms(*_three_boxes())
    assert isinstance(r, fpp.MergeResult) and not hasattr(fpp, "nms_result")

def test_nms_order_same_in_both_semantics():
    b = np.array([[0,0,10,10],[100,100,110,110],[200,200,210,210],[300,300,310,310]], np.float32)
    s = np.array([0.5, 0.9, 0.7, 0.8], np.float32); c = np.array([0, 1, 0, 1])
    assert fpp.nms(b, s, c).keep.tolist() == [1, 3, 2, 0]
    assert fpp.nms(b, s, c, semantics="supervision").keep.tolist() == [1, 3, 2, 0]
    # same for (N, 4, 2) corners of these boxes and for masks= covering these boxes

def test_with_nms_keeps_input_order():   # requires supervision
    det = sv.Detections(xyxy=b, confidence=s, class_id=c)
    assert np.array_equal(fpp.supervision.with_nms(det).xyxy, det.with_nms().xyxy)

def test_soft_nms_keep_is_input_order():
    r = fpp.soft_nms(*_four_boxes(), semantics="ensemble_boxes", score_threshold=0.0)
    assert np.all(np.diff(r.keep) > 0)
```

- [ ] **Step 2: Run** → fail (`nms` returns an ndarray; supervision order `[0 1 2 3]`; ensemble_boxes keep `[2 1 3 0]`).
- [ ] **Step 3: Implement.** `nms` = today's `nms_result` body; delete `nms_result`. For supervision semantics (axis-aligned, oriented, masks) permute every row field of the result with `_nms_order`. `fpp.soft_nms(semantics="ensemble_boxes")` sorts `keep` ascending (the drop-in `fastpipo.ensemble_boxes.soft_nms` calls `eb_soft_arrays` directly and keeps the reference layout). `supervision.with_nms` selects `np.sort(r.keep)`. Write the order rule into the docstrings of `MergeResult`, `SoftNmsResult`, `FusionResult` and `nms`.
- [ ] **Step 4: Run** the new tests and `python -m pytest -q tests/python/test_nms_cases.py tests/python/test_soft_nms_cases.py tests/python/test_obb_cases.py tests/python/test_mask_merge_cases.py tests/python/golden/test_adapter_supervision*.py tests/python/golden/test_soft_nms_golden.py tests/python/golden/test_nms_torchvision.py tests/python/golden/test_merge_tiles_methods.py tests/python/golden/test_obb_supervision_golden.py tests/python/property` → pass. Callers that used `fpp.nms(...)` as indices use `.keep`; golden tests that compared supervision NMS with the reference's input-order mask compare `np.sort(keep)`.
- [ ] **Step 5: Commit** `feat!: nms returns MergeResult; one row-order rule per result class`

### Task 4: Shared validators, threshold range, exception rule (F1, F2)

**Files:**
- Create: `python/fastpipo/_checks.py`
- Modify: `python/fastpipo/_api.py` (`_check_options`, `_merge_impl` gets `native: bool = True`), `python/fastpipo/_soft_nms.py`, `python/fastpipo/_fusion.py`, `python/fastpipo/_fusion_nd.py`, `python/fastpipo/_tiles.py`, `python/fastpipo/_classify.py`, `python/fastpipo/_decode.py`, `python/fastpipo/_tiling.py`, `python/fastpipo/_preprocess.py`, `python/fastpipo/_resize.py`, `python/fastpipo/_normalize.py`, `python/fastpipo/sahi.py` (passes `native=False`)
- Test: `tests/python/test_v010_api.py`; adjust `tests/python/test_*_validation.py` expectations that change type

**Interfaces:**
- Produces in `_checks.py`:
  - `check_real(value, name: str) -> float` — `TypeError` unless `int`, `float` or `np.integer`/`np.floating` (not `bool`/`np.bool_`); `ValueError` for NaN. ±inf passes.
  - `check_threshold(value, name: str = "threshold") -> float` — `check_real`, then `ValueError` unless `0 <= v <= 1`.
  - `check_int(value, name: str, minimum: int | None = None) -> int` — same type rule for integers.
  - `check_option(value, name: str, choices: Sequence[str], *, lower: bool = False) -> str` — `TypeError` unless `str`; `ValueError` naming every choice otherwise. `metric` uses `lower=True` (case-insensitive as today).
  - `check_bool` moves here from `_api._check_bool` (same behavior).
- `_merge_impl(..., native=True)`: with `native=False` the threshold is read with `float(...)` and only NaN is rejected (SAHI accepts any finite value), as today.

- [ ] **Step 1: Write the failing tests**

```python
NATIVE = [fpp.nms, fpp.greedy_nmm, fpp.nmm, fpp.non_maximum_weighted]
@pytest.mark.parametrize("fn", NATIVE)
@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_threshold_range(fn, bad):
    with pytest.raises(ValueError, match="threshold"):
        fn(*_three_boxes(), threshold=bad)
# plus soft_nms(semantics="ensemble_boxes", decay="linear", threshold=bad) once Task 5 renames it,
# and merge_tiles(..., threshold=bad) for greedy_nmm/nmm/nms/wbf

@pytest.mark.parametrize("bad", [None, "0.5", True])
def test_threshold_type(bad):
    with pytest.raises(TypeError, match="threshold"):
        fpp.nms(*_three_boxes(), threshold=bad)

def test_threshold_accepts_numpy_and_int_scalars():
    for t in (np.float32(0.5), np.float64(0.5), 0, 1):
        fpp.greedy_nmm(*_three_boxes(), threshold=t)

def test_option_errors():
    with pytest.raises(TypeError): fpp.nms(*_three_boxes(), metric=3)
    with pytest.raises(ValueError, match="'iou'"): fpp.nms(*_three_boxes(), metric="giou")
    with pytest.raises(TypeError): fpp.classify(np.ones(3), activation="softmax", top_k=None)

def test_sahi_drop_in_keeps_any_threshold():
    preds = np.array([[0, 0, 10, 10, 0.9, 0], [1, 1, 11, 11, 0.8, 0]], np.float32)
    fpp.sahi.greedy_nmm(preds, threshold=1.5)  # SAHI accepts any finite value; must not raise
```

- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement** `_checks.py` and replace the ad-hoc `float(...)`, `_METRICS.get(str(...))` and `isinstance` checks in the files listed with these helpers (numeric parameters: `threshold`, `sigma`, `score_threshold`, `top_k`, `num_models`, `tile_size`; option strings: `metric`, `semantics`, `method`, `conf_type`, `clustering`, `chain`, `output`, `activation`, `layout`, `pair_search`). The SAHI drop-in passes `native=False`. Messages keep naming the parameter.
- [ ] **Step 4: Run** the new tests and `python -m pytest -q tests/python/test_*_validation.py tests/python/test_edge_cases.py tests/python/golden/test_sahi* tests/python/golden/test_adapter* tests/python/test_ensemble_boxes_validation.py` → pass. Where an existing validation test expected `ValueError` for a wrong Python type, change it to `TypeError` (that is the rule); drop-in validation tests must not change.
- [ ] **Step 5: Commit** `feat!: shared validators; thresholds in [0, 1]; TypeError for wrong types`

### Task 5: Parameter names and defaults (A1, A2, A3, C1, C2, D6)

**Files:**
- Modify: `python/fastpipo/_soft_nms.py:52-160`, `python/fastpipo/_fusion.py:84-200,442-460`, `python/fastpipo/_fusion_nd.py:215-267`, `python/fastpipo/_api.py` (`greedy_nmm`, `nmm`, `nms`, `_merge_impl`, `_prepare_weight_xyxy`), `python/fastpipo/supervision.py` (internal calls), `python/fastpipo/_tiles.py` (internal calls), `python/fastpipo/_mask_merge.py`
- Test: `tests/python/test_v010_api.py`; rename keyword arguments in every caller

**Interfaces:**
- Produces:
  - `soft_nms(boxes, scores, class_ids=None, *, sigma=0.5, decay="gaussian", threshold=None, score_threshold=None, metric=None, class_agnostic=False, semantics=None, masks=None) -> SoftNmsResult`. `threshold` is used only by `semantics="ensemble_boxes"` with `decay="linear"` (default 0.5 there); passing it otherwise raises `TypeError`.
  - `weighted_boxes_fusion(..., threshold=0.5, metric=None, semantics=None, ...)`, `non_maximum_weighted(..., threshold=0.55, ...)`.
  - `greedy_nmm(..., metric=None, ..., weight_boxes=None, masks=None)`, `nmm(..., metric=None, ...)`, `nms(..., metric=None, ...)`.
  - `_api.resolve_metric(metric, function: str, semantics: str) -> int` (metric code): `None` → `"iou"` for `nms`, `soft_nms`, `wbf`, `nmw`; for `greedy_nmm`/`nmm` `"ios"` with sahi, `"iou"` with supervision (after semantics is resolved, so oriented and `masks=` input get `"iou"`).

- [ ] **Step 1: Write the failing tests**

```python
def test_threshold_name_everywhere():
    for fn in (fpp.soft_nms, fpp.weighted_boxes_fusion, fpp.non_maximum_weighted):
        assert "threshold" in inspect.signature(fn).parameters
        assert "iou_threshold" not in inspect.signature(fn).parameters
    assert "decay" in inspect.signature(fpp.soft_nms).parameters
    assert "weight_boxes" in inspect.signature(fpp.greedy_nmm).parameters

def test_soft_nms_threshold_only_for_linear_ensemble_boxes():
    with pytest.raises(TypeError, match="threshold"):
        fpp.soft_nms(*_three_boxes(), threshold=0.3)                     # supervision
    fpp.soft_nms(*_three_boxes(), semantics="ensemble_boxes", decay="linear", threshold=0.3)

def test_metric_default_follows_semantics():
    b, s = _ios_only_pair()   # IoS >= 0.5 and IoU < 0.5
    assert len(fpp.greedy_nmm(b, s).keep) == 1                            # sahi -> ios
    assert len(fpp.greedy_nmm(b, s, semantics="supervision").keep) == 2   # supervision -> iou
    assert inspect.signature(fpp.soft_nms).parameters["semantics"].default is None
```

- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement** the renames and defaults; update `docs/semantics.md` later (Task 9). The supervision drop-in keeps its own `iou_threshold` parameters and passes `threshold=` internally.
- [ ] **Step 4: Run** the new tests, then `grep -rn "iou_threshold=\|method=\"linear\"\|method='linear'\|xyxy=" python tests benchmarks` and fix every native caller (drop-in signatures keep `iou_threshold`), then `python -m pytest -q tests/python/test_soft_nms_cases.py tests/python/test_wbf_cases.py tests/python/test_obb_cases.py tests/python/test_greedy_nmm_supervision_cases.py tests/python/golden/test_soft_nms_golden.py tests/python/golden/test_wbf_*.py tests/python/golden/test_obb_supervision_golden.py tests/python/golden/test_adapter_supervision*.py tests/python/property` → pass. Tests that relied on `metric="ios"` with supervision semantics pass `metric="ios"` explicitly.
- [ ] **Step 5: Commit** `feat!: one threshold name, soft_nms decay=, weight_boxes=, metric and semantics defaults from semantics`

### Task 6: `merge_tiles` signature (A4, D1–D5)

**Files:**
- Modify: `python/fastpipo/_tiles.py:73-432`
- Test: `tests/python/test_v010_api.py`, `tests/python/test_merge_tiles.py`, `tests/python/test_merge_tiles_masks.py`, golden tests calling `merge_tiles`, `benchmarks/python/array_native_sliced.py` and other benchmark callers

**Interfaces:**
- Consumes: Task 4 validators, Task 5 names and `resolve_metric`.
- Produces (spec D):

```python
@overload
def merge_tiles(boxes: ArrayLike, scores: ArrayLike, class_ids: ArrayLike | None = None, *, tile_counts: ArrayLike,
                tiles: Tiles | ArrayLike, method: Literal["greedy_nmm", "nmm", "nms"] = ..., ...) -> MergeResult: ...
@overload
def merge_tiles(..., method: Literal["soft_nms"], ...) -> SoftNmsResult: ...
@overload
def merge_tiles(..., method: Literal["wbf"], ...) -> FusionResult: ...
def merge_tiles(boxes, scores, class_ids=None, *, tile_counts, tiles, method="greedy_nmm", image_shape=None,
                threshold=None, metric=None, class_agnostic=False, semantics=None, recheck_match=None, sigma=None,
                num_models=None, masks=None): ...
```

  Method-only parameters: `recheck_match` → `nmm`; `sigma` → `soft_nms`; `num_models` → `wbf`; `threshold` → every method except `soft_nms`. Passing one (not `None`) to another method raises `TypeError` naming the parameter and the method. `image_shape` replaces `full_shape` for the SAHI clamp and for masks; with a `Tiles` it is taken from `tiles.image_shape` and passing it raises `ValueError` (today's rule).

- [ ] **Step 1: Write the failing tests**

```python
def test_merge_tiles_class_ids_optional():
    r = fpp.merge_tiles(b, s, tile_counts=[2, 1], tiles=np.array([[0, 0], [5, 0]]))
    assert r.class_ids is None

@pytest.mark.parametrize("method,kw", [("nms", {"sigma": 0.1}), ("nms", {"num_models": 3}),
    ("soft_nms", {"threshold": 0.01}), ("soft_nms", {"recheck_match": False}), ("greedy_nmm", {"recheck_match": True})])
def test_merge_tiles_rejects_unused(method, kw):
    with pytest.raises(TypeError, match=next(iter(kw))):
        fpp.merge_tiles(b, s, tile_counts=[2, 1], tiles=offsets, method=method, semantics="supervision", **kw)

def test_merge_tiles_unknown_method_lists_all():
    with pytest.raises(ValueError, match="greedy_nmm.*nmm.*nms.*soft_nms.*wbf"):
        fpp.merge_tiles(b, s, tile_counts=[2, 1], tiles=offsets, method="foo")

def test_merge_tiles_image_shape_is_sahi_clamp():
    r1 = fpp.merge_tiles(b, s, tile_counts=[2, 1], tiles=offsets, image_shape=(8, 12))
    r2 = fpp.merge_tiles(b, s, tile_counts=[2, 1], tiles=fpp.Tiles(xyxy, (8, 12), "sahi"))  # same tiles
    assert np.array_equal(r1.boxes, r2.boxes)
    assert "full_shape" not in inspect.signature(fpp.merge_tiles).parameters
```

  (Pick `nmm` with `semantics="sahi"` for the `recheck_match` row where the method allows it; the test asserts the error for the methods that do not.)
- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement** the signature, the unused-parameter check before defaults are applied, the five-method error and the overloads (types from `_types.py`, Task 8; until then use string annotations).
- [ ] **Step 4: Run** the new tests, `grep -rn "merge_tiles(" python tests benchmarks` and update every call (positional `tile_counts, tile_offsets` → keywords, `full_shape=` → `image_shape=`), then `python -m pytest -q tests/python/test_merge_tiles*.py tests/python/golden/test_merge_tiles*.py tests/python/golden/test_inference_slicer*.py tests/python/golden/test_sahi_sliced*.py` (whichever exist) → pass.
- [ ] **Step 5: Commit** `feat!: merge_tiles keyword-only tiles, optional class_ids, image_shape, strict method parameters`

### Task 7: `tile_grid` pair order (E)

**Files:**
- Modify: `python/fastpipo/_tiling.py:41-52,221-264`
- Test: `tests/python/test_v010_api.py`, `tests/python/test_tiling_*.py`, golden tiling tests

**Interfaces:**
- Produces: `tile_grid(image_shape, tile_size=None, *, overlap_ratio=None, overlap_px=None, order=None, semantics="sahi") -> Tiles`. `order` is `None`, `"hw"` or `"wh"`; `_pair(value, name, check, order)` raises `TypeError("... is a pair: pass order='hw' or order='wh'")` for a pair without `order`, and swaps for `"wh"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_tile_pair_needs_order():
    with pytest.raises(TypeError, match="order='hw' or order='wh'"):
        fpp.tile_grid((100, 200), (50, 30))
    hw = fpp.tile_grid((100, 200), (50, 30), order="hw", overlap_ratio=0.0)
    wh = fpp.tile_grid((100, 200), (30, 50), order="wh", overlap_ratio=0.0)
    assert hw == wh and hw.xyxy[0].tolist() == [0, 0, 30, 50]

def test_tile_scalars_need_no_order():
    fpp.tile_grid((100, 200), 64); fpp.tile_grid((100, 200), 64, order="wh")

def test_supervision_slicer_port():   # requires supervision
    # sv.InferenceSlicer(slice_wh=(64, 48), overlap_wh=(8, 4)) offsets == tile_grid(..., (64, 48), overlap_px=(8, 4),
    # order="wh", semantics="supervision")
```

- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement**; update the docstring and every pair caller (`grep -rn "tile_grid(" python tests benchmarks`).
- [ ] **Step 4: Run** `python -m pytest -q tests/python/test_tiling_*.py tests/python/golden -k "tile or slic"` → pass.
- [ ] **Step 5: Commit** `feat!: tile_grid pairs need an explicit order`

### Task 8: Fusion dtype, mask decoder rules, large-integer note (B8, F3, F4)

**Files:**
- Modify: `python/fastpipo/_fusion.py:183-187` (supervision `out_dtype`), `python/fastpipo/_decode.py:243-249` (`_image_shape`), `:26-32`, `:97-140` (batch rule docstrings), `python/fastpipo/_api.py` (`greedy_nmm` / `nms` / `nmm` docstrings for F4)
- Test: `tests/python/test_v010_api.py`, `tests/python/test_paste_masks.py`

**Interfaces:**
- Produces: supervision WBF `out_dtype = np.result_type(box_dtype_after_policy, score_dtype, np.float32)` where `box_dtype_after_policy` is `float32` unless the input boxes are float32 or float64. `paste_masks(masks, boxes, image_shape, ...)` accepts a length-2 sequence or 1-D NumPy array of positive integers, or an `ImageMeta` (uses `orig_shape`).

- [ ] **Step 1: Write the failing tests**

```python
def test_wbf_int_boxes_give_float32():
    r = fpp.weighted_boxes_fusion(np.array([[0, 0, 10, 10]], np.int32), np.array([0.9], np.float32))
    assert r.boxes.dtype == np.float32

def test_wbf_reference_dtypes_unchanged():
    b = np.array([[0, 0, 0.5, 0.5]], np.float32); s = np.array([0.9], np.float32)
    assert fpp.weighted_boxes_fusion(b, s, semantics="ensemble_boxes").boxes.dtype == np.float64
    assert fpp.non_maximum_weighted(b.astype(np.float64), s).boxes.dtype == np.float32

def test_paste_masks_image_shape_forms():
    ref = fpp.paste_masks(m, bx, (20, 30), threshold=0.5)
    for shape in (np.array([20, 30]), [20, 30], meta_with_orig_shape_20x30):
        assert np.array_equal(fpp.paste_masks(m, bx, shape, threshold=0.5), ref)
    with pytest.raises(ValueError): fpp.paste_masks(m, bx, (20, 30, 3), threshold=0.5)
```

  (Before writing `test_wbf_reference_dtypes_unchanged`, run it against `HEAD` to confirm those are today's dtypes; the spec says they must not change.)
- [ ] **Step 2: Run** → `test_wbf_int_boxes_give_float32` and `test_paste_masks_image_shape_forms` fail; the reference-dtype test passes.
- [ ] **Step 3: Implement**; add the batch rule (F3) to the docstrings of `semantic_masks`, `resize_masks`, `masks_from_prototypes`, `paste_masks`, and the float32 precision note (F4) to the boxes docs of the merge functions.
- [ ] **Step 4: Run** `python -m pytest -q tests/python/test_v010_api.py tests/python/test_paste_masks.py tests/python/test_wbf_cases.py tests/python/golden/test_wbf_*.py tests/python/test_decode_*.py` → pass.
- [ ] **Step 5: Commit** `feat!: supervision WBF converts non-float boxes first; paste_masks image_shape forms`

### Task 9: Namespace and typing (G1–G5)

**Files:**
- Create: `python/fastpipo/_types.py`, `python/fastpipo/py.typed` (empty), `tests/python/test_typing.py`
- Modify: every public module in `python/fastpipo/` (annotations), `python/fastpipo/sahi.py` and `supervision.py` (`__all__`, private imports), `python/fastpipo/ensemble_boxes.py:30-33`, `python/fastpipo/_soft_nms.py` / `_fusion_nd.py` (helper names), `CMakeLists.txt:64-66`, `pyproject.toml` (wheel includes `py.typed` and `_core.pyi` if not picked up automatically), `benchmarks/python/check_dist.py`
- Test: `tests/python/test_typing.py`

**Interfaces:**
- Produces:
  - `_types.py`: `Metric = Literal["iou", "ios"]`, `Semantics = Literal["sahi", "supervision"]`, `SoftSemantics = Literal["supervision", "ensemble_boxes"]`, `FusionSemantics = Literal["supervision", "ensemble_boxes"]`, `TileMethod = Literal["greedy_nmm", "nmm", "nms", "soft_nms", "wbf"]`, `Decay = Literal["gaussian", "linear"]`, `Order = Literal["hw", "wh"]`.
  - Renamed helpers: `_soft_nms._sv_decayed`, `_soft_nms._sv_decayed_obb`, `_soft_nms._eb_soft_arrays`, `_fusion_nd._fuse_rows`.
  - `fastpipo.sahi.__all__ = ["FastGreedyNMMPostprocess", "FastNMMPostprocess", "FastNMSPostprocess", "greedy_nmm", "installed_nmm_recheck_match", "nmm", "nms", "register", "unregister"]`.
  - `fastpipo.supervision.__all__ = ["box_soft_non_max_suppression", "box_weighted_box_fusion", "from_compact_mask", "oriented_box_soft_non_max_suppression", "to_compact_mask", "with_nmm", "with_nms", "with_soft_nms"]`.
  - `CMakeLists.txt`: `nanobind_add_stub(_core_stub MODULE fastpipo._core OUTPUT _core.pyi PYTHON_PATH ... DEPENDS _core)` and `install(FILES ${CMAKE_CURRENT_BINARY_DIR}/_core.pyi DESTINATION fastpipo)`, inside `if(FASTPIPO_BUILD_PYTHON)`.
  - `check_dist.py`: wheels must contain `fastpipo/py.typed` and `fastpipo/_core.pyi`; sdists `python/fastpipo/py.typed`.

- [ ] **Step 1: Write the failing tests** in `tests/python/test_typing.py`:

```python
MODULES = [fastpipo, fastpipo.sahi, fastpipo.supervision, fastpipo.ensemble_boxes]

@pytest.mark.parametrize("mod", MODULES, ids=lambda m: m.__name__)
def test_all_is_exact(mod):
    public = {n for n in vars(mod) if not n.startswith("_")} - {"annotations"}
    assert set(mod.__all__) == public - _MODULE_IMPORTS   # submodules of fastpipo are allowed in fastpipo.__all__

@pytest.mark.parametrize("name", _public_callables())   # every function, class and method in every __all__
def test_hints_resolve(name):
    obj = _resolve(name)
    typing.get_type_hints(obj, localns=_reference_namespace())   # {"sv": supervision, "ObjectPrediction": ...}
    assert _all_params_annotated(obj)

def test_py_typed_and_stub_installed():
    root = pathlib.Path(fastpipo.__file__).parent
    assert (root / "py.typed").exists() and (root / "_core.pyi").exists()
```

  `_reference_namespace()` imports supervision and SAHI with `pytest.importorskip`, so `FASTPIPO_REQUIRE_REFERENCES` turns a missing reference into a failure.
- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement.** Annotate with `numpy.typing.ArrayLike` for inputs, `np.ndarray` for outputs, the `Literal` aliases for options; adapter references as strings under `if TYPE_CHECKING:` imports. Remove `np`, `annotations` and similar leaks from `dir()` only where `__all__` does not already hide them (the test checks `__all__`, not `dir()`).
- [ ] **Step 4: Run** `python -m pip install -e . --no-build-isolation -q && python -m pytest -q tests/python/test_typing.py` → pass; then build and check the distributions: `python -m build -o /tmp/dist10 && python benchmarks/python/check_dist.py /tmp/dist10/*` → exit 0.
- [ ] **Step 5: Commit** `feat: __all__ for the adapters, private helper names, annotations, py.typed and _core.pyi`

### Task 10: Documents, decision log, version, full verification (H)

**Files:**
- Modify: `CHANGELOG.md`, `README.md`, `docs/semantics.md`, `docs/architecture.md`, `docs/decisions.md`, `.kiro/steering/tech.md`, `.kiro/steering/structure.md` (new files `_checks.py`, `_types.py`, `py.typed`, `test_v010_api.py`, `test_typing.py`), `pyproject.toml`, `python/fastpipo/__init__.py`, `CONTRIBUTING.md` if it shows old calls
- Test: full suite

- [ ] **Step 1: CHANGELOG** — `## 0.10.0 - unreleased` with a migration table, one row per breaking change: old call → new call (threshold names, `decay=`, `weight_boxes=`, `nms` → `.keep`, `nms_result` → `nms`, `GreedyNmmResult` → `MergeResult`, `groups` layout, `class_ids` None, supervision NMS order, ensemble_boxes soft-NMS `keep` order, metric defaults, `soft_nms` semantics default, `merge_tiles` keywords and `image_shape`, `tile_grid(order=)`, threshold range, `TypeError` rule, WBF int dtype, `==` on results, private helper names).
- [ ] **Step 2: Docs.** `docs/semantics.md`: a table of what `semantics=None` and `metric=None` resolve to per function and box shape; the row-order rules (B3); the `Groups` rule (B1); the WBF dtype exception (B8); the tile `order` rule; replace `nms_result` and `iou_threshold` mentions. README examples use the new calls. `docs/architecture.md`: `_checks.py`, `_types.py`, the `Groups` layout. `.kiro/steering/tech.md`: parameter names, defaults from semantics, exception rule, `[0, 1]` thresholds.
- [ ] **Step 3: Decision rows** (date of the work) for every item in spec H5; the `nms` row says it reverses the 30 Nov 2026 "NMS API" row; the B8 row records the ensemble-boxes dtype exception.
- [ ] **Step 4: Version** `0.10.0` in `pyproject.toml` and `python/fastpipo/__init__.py`.
- [ ] **Step 5: Leftover scan** — `grep -rn "nms_result\|GreedyNmmResult\|full_shape\|tile_offsets\|iou_threshold" python README.md docs tests benchmarks` → only drop-in signatures, their tests, reference calls, and historical CHANGELOG/decision text.
- [ ] **Step 6: Full verification** — rebuild; full Python suite (background, about 16 min) → 0 failed; C++ normal and ASan → 109 passed; NumPy 1.26 venv (`/tmp/np126`) on the files touched in Tasks 1–9 → pass; CPU ML venv (`/tmp/mlvenv`) full suite → pass; `python -m build` + `check_dist.py` + `twine check --strict` → clean; `/tmp/alv/bin/actionlint` if any workflow changed.
- [ ] **Step 7: Commit** `docs: v0.10 migration notes, semantics tables, decision rows, version 0.10.0`
