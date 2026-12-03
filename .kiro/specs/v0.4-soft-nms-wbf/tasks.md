# Implementation plan: v0.4 — soft-NMS, WBF and an ensemble-boxes drop-in (HBB)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fpp.soft_nms`, `fpp.weighted_boxes_fusion`, `fpp.non_maximum_weighted`, `fastpipo.ensemble_boxes` (the 10
names of ensemble-boxes 1.0.11) and `fastpipo.supervision` soft-NMS/WBF reproduce supervision 0.32.3 and
ensemble-boxes 1.0.11 bit for bit on HBB, except for the documented differences; version 0.4.0, not released.

**Architecture:**
- C++ handles pair search, IoU, and the sequential loops: soft-NMS selection, WBF and NMW clustering, and fused-box
  arithmetic. The search uses the existing `UniformGrid`, plus a new envelope index for moving fused boxes.
- Python does the rest:
  - ensemble-boxes input handling (lists, prefilter, clamp, weights);
  - every `exp`;
  - the `conf_type` rescales;
  - the experimental WBF's set-ordered members;
  - supervision's `Fraction` path.
- Each Python step calls the same NumPy functions as the reference.

**Tech Stack:** C++17, nanobind, Catch2, Python 3.10+, NumPy 1.26/2.x, pytest, hypothesis; references
`supervision==0.32.3`, `ensemble-boxes==1.0.11`.

**Spec:** `.kiro/specs/v0.4-soft-nms-wbf/design.md` (approved 2 Dec 2026). Read it before every task, especially
"Reference behavior", "Exactness plan" and "NaN and inf".

## Global Constraints

- Environment: `~/miniforge3/envs/fastpipo-spike/bin/python` (prepend its `bin` to `PATH`; the system cmake is 3.16).
- Rebuild after C++ changes: `python -m pip install -e . --no-build-isolation -q`.
- C++ tests:
  `cmake -S . -B build/cpp -DFASTPIPO_BUILD_TESTS=ON -DFASTPIPO_BUILD_PYTHON=OFF && cmake --build build/cpp -j && ctest --test-dir build/cpp --output-on-failure`.
- Full Python suite: `python -m pytest -q -p no:cacheprovider tests/python`. It must pass after every task that changes
  code. v0.1–v0.3 tests pass unchanged; never edit an existing expectation.
- Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. Never change
  git config, push or tag. Check the diff for secrets.
- No new runtime dependency. `ensemble-boxes==1.0.11` (which pulls in numba and pandas) is a test and benchmark
  dependency only. `fastpipo.ensemble_boxes` imports `ensemble_boxes` lazily, only in the four forwarders.
- Core C++ includes no Python headers. `-ffp-contract=off` stays PUBLIC.
- No `exp`, `log` or `pow` in C++ for any value that reaches a result. `frexp`/`ldexp` are exact and allowed.
- Exactness:
  - Golden comparisons use `np.array_equal` with dtype checked, and no tolerance.
  - Scores are distinct per bucket (`datasets.distinct_scores`) wherever the reference sorts with an unstable
    `argsort`.
  - Where the reference order is deterministic (supervision WBF, ensemble-boxes soft-NMS), ties are tested too.
- NaN/inf: follow the design's "NaN and inf" table exactly. Raise only where it says; accept everything else.
- Copying supervision or ensemble-boxes code is allowed only with its MIT notice at the top of the file that holds it.
- `.github/workflows/ci.yml` installs from `requirements-test.txt`. Keep the NumPy 1.26 job running the ensemble-boxes
  golden tests, because the NEP 50 rule differs there.
- Model weights and dataset images are never committed. English only. Add only the tests listed here.

## Review Focus

1. **Zero-weight or zero-score clusters in ensemble-boxes.** A model with `weights=[0, 1]`, or scores of exactly 0
   kept by `skip_box_thr=0.0`, makes `conf == 0`. The reference then divides by zero and returns NaN or inf
   coordinates with a RuntimeWarning. The drop-in must return the same bits (NaN included), not raise, because the
   input is finite. Pinned in Task 5 (`test_eb_zero_conf_cluster_matches`).
2. **Empty models and labels that vanish.** Some models have empty lists, or every box of a label is filtered out.
   - WBF and NMW return what the reference returns.
   - Empty everywhere gives `zeros((0, 4)), zeros(0), zeros(0)`.
   - The experimental WBF raises the reference's `ValueError` when a label empties.

   Pinned in Task 5 (`test_eb_empty_inputs_match`).
3. **Non-integer labels.** WBF and NMW bucket by `int(label)`, so 1.7 and 1.2 are one label. soft-NMS and NMS bucket by
   `np.unique(labels)`, so they stay separate, and the output dtype follows the label array. Pinned in Task 5
   (`test_eb_float_labels_match`).
4. **All-duplicate clusters.** 5,000 identical boxes in one label: the moving fused box never moves. The envelope index
   must not degrade to O(N²) memory or produce more than one cluster. Pinned in Task 3
   (`test_wbf_sv_all_duplicates`) and Task 4 (`test_wbf_eb_all_duplicates`).
5. **Input containers.** Nested Python lists, float32 NumPy arrays and mixed per-model dtypes must give the same result
   as the reference, which converts with `float()` or `np.concatenate`. Pinned in Task 5
   (`test_eb_input_containers_match`).

---

### Task 1: Reference probe, test dependency and exact rules

Before any implementation code exists, this task establishes the facts the later tasks depend on.

**Files:**
- Modify: `requirements-test.txt` (add `ensemble-boxes==1.0.11`), `requirements-bench.txt` (same pin)
- Create: `benchmarks/python/v0_4_step0.py`
- Create: `benchmarks/results/v0.4_step0/README.md`, `benchmarks/results/v0.4_step0/step0.json`
- Modify: `docs/semantics.md` (new section "v0.4 reference rules")
- Modify: `benchmarks/datasets/synthetic.py` (add `ensemble_lists`)
- Create: `tests/python/golden/ensemble_reference.py`

**Interfaces:**
- Produces:
  - `synthetic.ensemble_lists(n_per_model: int, n_models: int = 3, num_classes: int = 3, seed: int = 0,
    jitter: float = 0.02, out_of_range: bool = False, dtype=np.float64) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]`.
    It returns `boxes_list, scores_list, labels_list` in [0, 1]: the same objects seen by `n_models` models, each with
    a jittered copy. With `out_of_range=True`, about 5% of the coordinates fall outside [0, 1] and about 2% of the
    boxes are inverted.
  - `ensemble_reference.py`:
    - `import_reference()` returns the `ensemble_boxes` module, or calls `pytest.skip`.
    - `assert_same(ref, got)` asserts every array of the tuple with `np.array_equal(..., equal_nan=True)` and equal
      dtype.
  - `docs/semantics.md` "v0.4 reference rules": the exact operation sequence and dtype of every step listed below.
    Later tasks implement from that section.

- [ ] **Step 1: Install and pin.** Add the pins, run `python -m pip install ensemble-boxes==1.0.11`, and check
  `python -c "import ensemble_boxes, numba, pandas; print('ok')"`.
- [ ] **Step 2: Write `v0_4_step0.py`.** Each probe prints and stores PASS/FAIL with numbers:
  1. `np.exp` bit-identity. For float32 and float64, lengths 1–4096 and offsets 0–63, `np.exp(a[off:off+L])` equals
     the same slice of `np.exp(a)` on 1,000,000 values in [-40, 0].
  2. Summation order of `np.where(mask, ious**2, 0.0).sum(axis=0)`. Is it equal to a sequential row-order sum, for
     float32 and float64 IoU matrices of sizes 8–3000? Also record the dtype of `box_iou_batch` and of the sum.
  3. NEP 50 division. `f32_array /= np.float64(c)` versus `f32(f64(a) / c)` and `f32(a) / f32(c)`, recording which one
     the installed NumPy does. Run the probe again under NumPy 1.26.4 in a throwaway venv:
     `python -m venv /tmp/np126 && /tmp/np126/bin/pip install -q numpy==1.26.4 && /tmp/np126/bin/python benchmarks/python/v0_4_step0.py --probe nep50`.
     Record both results.
  4. The numba typing of `nms_float_fast` on float32 input. Is `ovr` float64 from
     `(f32 areas_i + f32 areas_j) - f64 inter`, with `w = max(0.0, f32 diff)` widened to float64? Compare it with a
     hand formula over 100,000 pairs.
  5. The dtype path of `cpu_soft_nms_float` for (boxes, scores) in {f32, f64}² and for the linear and Gaussian
     methods: the weight dtype, the product dtype, and the stored score dtype.
  6. ensemble-boxes WBF `get_weighted_box`. Does a C-style loop reproduce it bit for bit on 10,000 random clusters?
     The loop does f32 accumulation with `coords = f32(f64(coords) + score*b)`, then the probe-3 division rule. Do the
     same for NMW and experimental WBF (`(score*coords).sum(axis=0)` on `(k, 4)`, k up to 50).
  7. supervision `_box_overlap_float64` and `_fuse_single_class_boxes`. Does a C-style loop reproduce them bit for bit
     on 10,000 random clusters, including the `frexp`/`ldexp` scaling?
- [ ] **Step 3: Run and record.** Run `python benchmarks/python/v0_4_step0.py --out benchmarks/results/v0.4_step0/step0.json`.
  Write the README with machine, NumPy and numba versions, and each result.
  - Expected: every probe passes on this machine.
  - If probe 1 fails, the plan B in the design's "Exactness plan" applies. Note it in the README before continuing.
  - If 2, 4, 5, 6 or 7 fail, the rule in `docs/semantics.md` describes what was found, and later tasks follow the
    doc, not this plan's guess.
- [ ] **Step 4: Write `docs/semantics.md` "v0.4 reference rules".** Cover each of the 7 points, plus the input
  handling of the design's "Reference behavior". Do not paste code; write the operation sequences.
- [ ] **Step 5: Add `ensemble_lists` and `ensemble_reference.py`.** Smoke-check them:
  `python -c "import sys; sys.path.insert(0,'benchmarks'); from datasets import synthetic as s; b,c,l=s.ensemble_lists(100); print(len(b), b[0].shape)"`.
  Expected: `3 (100, 4)`.
- [ ] **Step 6: Commit** `step0: v0.4 reference probe, ensemble-boxes test pin, exact rules in semantics.md`.

---

### Task 2: soft-NMS core and `fpp.soft_nms`

**Files:**
- Create: `include/fastpipo/algorithms/soft_nms.hpp`, `src/core/soft_nms.cpp`
- Modify: `CMakeLists.txt` (add `src/core/soft_nms.cpp`), `include/fastpipo/types.hpp`
  (`enum class Semantics { Sahi, Supervision, EnsembleBoxes };`)
- Modify: `src/bindings/module.cpp`
- Create: `python/fastpipo/_soft_nms.py`
- Modify: `python/fastpipo/_result.py`, `python/fastpipo/__init__.py`
- Create: `tests/cpp/test_soft_nms.cpp` (add to `tests/cpp/CMakeLists.txt`)
- Create: `tests/python/test_soft_nms_cases.py`, `tests/python/golden/test_soft_nms_golden.py`

**Interfaces:**
- Consumes: `UniformGrid<T>`, `HbbGeometry<T>::metric_sv`, Task 1 rules.
- Produces:
  - C++ (namespace `fastpipo`):
    - `enum class PairRule { SupervisionMetric, EnsembleSoft, EnsembleNms };`
    - `template <class Geometry, typename T> PairList<W> overlap_pairs(const T* boxes, const std::int64_t* class_ids, std::size_t n, PairRule rule, Metric metric)`,
      with `struct PairList<W> { std::vector<std::int64_t> i, j; std::vector<W> value; }`. It holds every same-bucket
      pair `i < j` with positive intersection. `W` is the dtype that Task 1 recorded for the rule: T for
      `EnsembleSoft`, double for `EnsembleNms`, and the `box_iou_batch` dtype for supervision.
    - `template <typename T, typename R> std::vector<R> sv_decay_sum(const PairList<R>&, const std::int64_t* rank, std::size_t n)`
      returns `S_j`, summed in rank order of i as Task 1 recorded.
    - `template <typename S, typename W> SelectResult<S> soft_select(const S* scores, const std::int64_t* class_ids, std::size_t n, const PairList<W>& pairs, const W* weights)`
      returns `struct SelectResult<S> { std::vector<S> scores; std::vector<std::int64_t> layout; }`. The scores are
      decayed, in input order. `layout` is the final per-bucket order, with buckets in ascending class id. The loop is
      the reference's swap layout: argmax first index with an indexed heap, a swap only when `tscore < maxscore`, and
      the product dtype as Task 1 recorded.
    - `template <typename T> std::vector<std::int64_t> eb_nms(const T* boxes, const T* scores, const std::int64_t* class_ids, std::size_t n, double iou_thr)`:
      `nms_float_fast` per bucket, with FastPiPo tie order and `ovr <= thr` kept. It returns kept indices, buckets in
      ascending class id.
  - Bindings: `_core.overlap_pairs_f32/f64(boxes, class_ids|None, rule:int, metric:int) -> (i, j, value)`,
    `_core.sv_decay_sum_f32/f64(i, j, value, rank, n) -> S`,
    `_core.soft_select(scores, class_ids|None, i, j, weights) -> (scores, layout)`, dispatching on the score and
    weight dtypes (4 instantiations), and `_core.eb_nms_f32/f64(boxes, scores, class_ids|None, iou_thr) -> keep`. All
    release the GIL.
  - Python: `fpp.soft_nms(boxes, scores, class_ids=None, *, sigma=0.5, method="gaussian", iou_threshold=0.5,
    score_threshold=None, metric="iou", class_agnostic=False, semantics="supervision") -> SoftNmsResult`.
    `@dataclass(frozen=True) class SoftNmsResult: scores: np.ndarray; keep: np.ndarray`:
    - `scores` are the decayed scores in input order.
    - `keep` is int64. With supervision semantics it holds the input indices with score `> score_threshold` in input
      order (all of them when None). With ensemble-boxes semantics it holds the final layout filtered by
      `> score_threshold` (`thresh`).
  - Rules:
    - supervision: Gaussian only, IoU or IoS, `sigma > 0` else `ValueError`.
    - ensemble_boxes: `method` is `"gaussian"` or `"linear"`, metric `"iou"` only, and `iou_threshold` is `Nt` for
      linear.
    - `sigma` and the thresholds accept ±inf; NaN raises `ValueError` naming the argument.
    - NaN/inf in boxes or scores raises (core policy).
    - `(N, 4, 2)` raises `NotImplementedError` naming v0.5.

- [ ] **Step 1: Write the C++ tests** in `test_soft_nms.cpp`:
  - `overlap_pairs` on three boxes returns only the two overlapping pairs, with hand IoUs.
  - `soft_select` on two identical boxes, weight `w`, gives scores `{0.9, 0.8*w}` and layout `{0, 1}`.
  - With three boxes where the decay reorders the selection, the layout matches a hand trace.
  - `eb_nms` keeps `{0, 2}` on a hand example.
- [ ] **Step 2: Build the C++ tests and see them fail** (link errors or failures).
- [ ] **Step 3: Implement the C++ functions** with the signatures above. Pair search uses `UniformGrid` when the
  bucket has at least 64 boxes, otherwise brute force.
- [ ] **Step 4: Run the C++ tests.** Expected: pass.
- [ ] **Step 5: Write the Python tests.**
  - `test_soft_nms_cases.py`:
    - `test_soft_nms_two_identical_boxes`: sv, sigma 0.5, scores `[0.9, 0.8]` give `[0.9, 0.10826823]` (`np.round`,
      9 digits).
    - `test_soft_nms_never_raises_score`: hypothesis, decayed ≤ input.
    - `test_soft_nms_input_order_independent`: hypothesis with distinct scores, both semantics. A permuted input gives
      the permuted scores and the same kept set.
    - `test_soft_nms_validation`: sigma 0 (sv) raises; NaN sigma raises; `sigma=np.inf` gives an unchanged result;
      `method="linear"` with sv raises; `metric="ios"` with ensemble_boxes raises; `(N, 4, 2)` raises
      `NotImplementedError`; N=0 gives empty arrays.
  - `test_soft_nms_golden.py`:
    - `test_soft_nms_sv_golden[dataset, dtype, metric, agnostic]`: against `sv.box_soft_non_max_suppression` on
      `clustered`, `dense_cluster` and `seam` (n=1000, 5000), float32 and float64, IoU and IoS. Bit-exact on
      `scores`.
    - `test_soft_nms_eb_golden[dtype_boxes, dtype_scores, method]`: per label, against
      `ensemble_boxes.ensemble_boxes_nms.cpu_soft_nms_float` on `clustered` boxes scaled to [0, 1] (n=500, 3000).
      `keep` and the kept scores are bit-exact.
    - `test_soft_nms_eb_ties`: equal scores in one bucket match the reference layout exactly.
- [ ] **Step 6: Run them and see them fail.** Expected: `AttributeError: module 'fastpipo' has no attribute 'soft_nms'`.
- [ ] **Step 7: Implement `python/fastpipo/_soft_nms.py`.**
  - ensemble_boxes: pairs, then `w` with the reference's exact ufunc sequence on one contiguous array, then
    `soft_select`.
  - supervision: rank by the FastPiPo tie rule, pairs with `SupervisionMetric`, `sv_decay_sum`, then
    `scores_sorted.astype(dtype) * np.exp(-S / sigma)` with the reference's score dtype.
  - Export `soft_nms` and `SoftNmsResult` from `fastpipo`.
- [ ] **Step 8: Run the new tests and the full suite.** Expected: pass.
- [ ] **Step 9: Commit** `feat: soft-NMS core and fpp.soft_nms (supervision and ensemble-boxes rules)`.

---

### Task 3: WBF, supervision rule

**Files:**
- Create: `include/fastpipo/spatial/envelope_index.hpp`, `include/fastpipo/algorithms/fusion.hpp`,
  `src/core/fusion.cpp` (add to `CMakeLists.txt`)
- Modify: `src/bindings/module.cpp`, `python/fastpipo/_result.py`, `python/fastpipo/__init__.py`
- Create: `python/fastpipo/_fusion.py`, `python/fastpipo/_fusion_exact.py`
- Create: `tests/cpp/test_fusion.cpp`, `tests/python/test_wbf_cases.py`, `tests/python/golden/test_wbf_sv_golden.py`,
  `tests/python/property/test_envelope_index.py`

**Interfaces:**
- Produces:
  - `template <typename T> class EnvelopeIndex`:
    - a dynamic multi-level uniform grid of cluster envelopes;
    - `insert(cluster, x1, y1, x2, y2)`;
    - `grow(cluster, x1, y1, x2, y2)`, which re-inserts only when the cell range changes;
    - `template <class F> void for_each_candidate(x1, y1, x2, y2, F&& f)`, which calls `f(cluster)` once for every
      cluster whose envelope intersects the query with positive area.

    The envelope of a cluster is the bounding box of its members and of its current fused box. The fused box goes in
    because float32 rounding can move a mean outside the members.
  - `template <typename T> SvFusion sv_wbf(const double* boxes, const double* scores, const std::int64_t* class_ids, std::size_t n, Metric metric, double thr)`.
    It visits each bucket in stable descending-score order, then matches against the fused boxes with
    `_box_overlap_float64` arithmetic. The argmax goes to the lowest cluster index on ties, with a strict `> thr`. It
    then applies the offset and `frexp`/`ldexp` update. It returns
    `struct SvFusion { std::vector<double> boxes; std::vector<double> weight_sums; std::vector<std::int64_t> sizes; std::vector<std::int32_t> exponents; std::vector<std::int64_t> class_ids, indptr, indices; }`,
    with clusters per bucket (ascending class id) in creation order.
  - Binding: `_core.sv_wbf(boxes f64, scores f64, class_ids|None, metric, thr) -> tuple` of the same fields.
  - Python: `fpp.weighted_boxes_fusion(boxes, scores, class_ids=None, *, iou_threshold=0.5, metric="iou",
    semantics="supervision", num_models=None, conf_type="avg", model_ids=None, model_weights=None,
    allows_overflow=False, clustering="sequential") -> FusionResult`.
    `@dataclass(frozen=True) class FusionResult: boxes: np.ndarray; scores: np.ndarray; class_ids: np.ndarray | None; groups: Groups`.
    - With supervision semantics, boxes and scores are cast to `result_type(input dtype, float32)` and sorted by
      stable descending score.
    - `groups.merged` is all True.
    - `class_ids` is None when the input had none.
    - In this task, the ensemble-boxes-only arguments raise `ValueError` when used with supervision semantics.
  - `_fusion_exact.sv_wbf_exact(boxes, scores, class_ids, metric, thr, num_models)`: supervision's `Fraction` loop
    (MIT notice). It is selected by `_needs_exact(boxes, scores)`, which uses the reference condition.

- [ ] **Step 1: Write the C++ tests.** `EnvelopeIndex` returns a cluster after `grow` moves it into the query, and never
  returns one twice. `sv_wbf` on two boxes `[0,0,10,10]` 0.9 and `[1,1,11,11]` 0.8 gives one cluster with score
  `0.85`.
- [ ] **Step 2: Build the C++ tests and see them fail.**
- [ ] **Step 3: Implement** `envelope_index.hpp`, then `sv_wbf`. The index is used when `thr >= 0` and the bucket has
  at least 64 boxes; brute force otherwise.
- [ ] **Step 4: Run the C++ tests.** Expected: pass.
- [ ] **Step 5: Write the Python tests.**
  - `test_envelope_index.py`: hypothesis property, `sv_wbf` through the index equals brute force
    (`pair_search` forced via a private flag).
  - `test_wbf_cases.py`:
    - `test_wbf_sv_docstring_examples`: supervision's two docstring examples give `0.85`, then `[0.9, 0.85]` and
      `[0.85, 0.45]` with `num_models=2`.
    - `test_wbf_sv_all_duplicates`: 5,000 identical boxes give one cluster, `groups.indptr == [0, 5000]`.
    - `test_wbf_groups_partition`: hypothesis, supervision semantics. The group indices are a permutation of
      `range(N)`.
    - `test_wbf_validation`: NaN/inf boxes or scores raise; negative score raises; inverted box raises (supervision
      rules); `iou_threshold=1.5` raises; `(N, 4, 2)` raises `NotImplementedError`.
  - `test_wbf_sv_golden.py`:
    - `test_wbf_sv_golden[dataset, dtype, metric, with_class, num_models]`: bit-exact on the whole output array
      against `sv.box_weighted_box_fusion`. Datasets: `clustered`, `dense_cluster`, `seam` (n=1000, 5000).
    - `test_wbf_sv_ties`: equal and all-zero scores, bit-exact.
    - `test_wbf_sv_exact_path`: both trigger conditions (coordinates of 1e305; scores `[1.0, 1e-310]`), bit-exact,
      run without importing supervision inside fastpipo.
- [ ] **Step 6: Run them and see them fail.**
- [ ] **Step 7: Implement `_fusion.py` (supervision branch) and `_fusion_exact.py`.** Export the names.
- [ ] **Step 8: Run the new tests and the full suite.** Expected: pass.
- [ ] **Step 9: Commit** `feat: WBF core with moving-box envelope index; fpp.weighted_boxes_fusion (supervision rule)`.

---

### Task 4: WBF and NMW, ensemble-boxes rule

**Files:**
- Modify: `include/fastpipo/algorithms/fusion.hpp`, `src/core/fusion.cpp`, `src/bindings/module.cpp`,
  `python/fastpipo/_fusion.py`, `python/fastpipo/__init__.py`
- Modify: `tests/cpp/test_fusion.cpp`
- Create: `tests/python/golden/test_wbf_eb_golden.py`

**Interfaces:**
- Consumes: `EnvelopeIndex`, Task 1 rules 3 and 6.
- Produces:
  - `EbFusion eb_fuse(const double* boxes, const double* scores, const double* weights, const std::int64_t* class_ids, const std::int64_t* order, std::size_t n, double thr, EbMode mode, bool conf_max, bool f32_scalar_division)`
    with `enum class EbMode { Wbf, Nmw };` and
    `struct EbFusion { std::vector<double> boxes, scores, weights; std::vector<std::int64_t> class_ids, indptr, indices; }`.
    - `order` is the Python-computed visit order: per bucket, descending score with the FastPiPo tie rule.
    - Buckets are visited in ascending class id (Python assigns codes in first-seen label order).
    - WBF matches against fused boxes through `EnvelopeIndex`. NMW matches against first boxes through `UniformGrid`.
    - Brute force when `thr < 0`.
    - A singleton keeps its float64 row. A joined cluster stores the float32-rounded row of `get_weighted_box`.
  - `Csr seed_neighbors(const double* boxes, const std::int64_t* class_ids, std::size_t n, double thr)` with
    `struct Csr { std::vector<std::int64_t> indptr, indices; }`. The rows are already in the reference's per-label
    sorted order. For each row, it lists the same-label rows whose experimental-WBF IoU (the `get_iou_matrix` operation
    order) is `> thr`, ascending. Brute force when `thr < 0`.
  - Bindings: `_core.eb_fuse(...)` and `_core.seed_neighbors(...)`.
  - Python:
    - `fpp.weighted_boxes_fusion(..., semantics="ensemble_boxes")` takes `model_ids` (int64 `(N,)`, default zeros),
      `model_weights` (`(M,)`, default ones), `conf_type` in `{"avg", "max", "box_and_model_avg", "absent_model_aware_avg"}`
      and `allows_overflow`. The `conf_type` rescale runs in Python with the reference's NumPy calls per cluster.
    - `clustering="seed"` is the experimental WBF. Python builds `list(set(neighbors) - used)` per seed exactly as the
      reference does, and fuses with `(b[:, 1:2] * b[:, 4:]).sum(axis=0)`.
    - `fpp.non_maximum_weighted(boxes, scores, class_ids=None, *, iou_threshold=0.55, model_ids=None, model_weights=None) -> FusionResult`.
    - These functions do not clamp or prefilter, and they raise on NaN/inf boxes or scores.
    - `f32_scalar_division = np.lib.NumpyVersion(np.__version__) < "2.0.0"`, per Task 1 probe 3.

- [ ] **Step 1: Write the C++ tests.** `eb_fuse` WBF on a hand pair gives float32-rounded coordinates. NMW weights by
  `score * iou(b, first)`. A singleton row stays float64. `seed_neighbors` is correct on a 4-box example.
- [ ] **Step 2: Build the C++ tests and see them fail.**
- [ ] **Step 3: Implement** `eb_fuse` and `seed_neighbors`.
- [ ] **Step 4: Run the C++ tests.** Expected: pass.
- [ ] **Step 5: Write the golden tests in `test_wbf_eb_golden.py`.** Each compares the core call (rows already
  prefiltered by the test, through the reference's `prefilter_boxes`) with the reference's per-label internals,
  bit-exact.
  - `test_wbf_eb_golden[conf_type, allows_overflow, n_models, weights]`
  - `test_nmw_eb_golden[n_models, weights]`
  - `test_wbf_experimental_golden[conf_type in ("avg", "box_and_model_avg", "absent_model_aware_avg"), allows_overflow]`
  - `test_wbf_eb_all_duplicates`: 5,000 identical rows give one cluster, matching the reference.
  - `test_wbf_eb_groups_partition` (in `tests/python/test_wbf_cases.py`): hypothesis, for WBF, NMW and seed
    clustering. The group indices are a permutation of `range(N)`.
- [ ] **Step 6: Run them and see them fail.**
- [ ] **Step 7: Implement the ensemble branch** of `_fusion.py` and `non_maximum_weighted`.
- [ ] **Step 8: Run the new tests and the full suite.** Expected: pass.
- [ ] **Step 9: Commit** `feat: ensemble-boxes WBF, NMW and seed clustering in the core`.

---

### Task 5: `fastpipo.ensemble_boxes` drop-in

**Files:**
- Create: `python/fastpipo/ensemble_boxes.py`, `python/fastpipo/_ensemble_fallback.py`
- Modify: `python/fastpipo/__init__.py` (import the submodule)
- Create: `tests/python/golden/test_ensemble_boxes_dropin.py`, `tests/python/test_ensemble_boxes_validation.py`

**Interfaces:**
- Consumes: `fpp.soft_nms`, `fpp.weighted_boxes_fusion`, `fpp.non_maximum_weighted`, `_core.eb_nms_*`.
- Produces:
  - Module `fastpipo.ensemble_boxes` with exactly these names, signatures and defaults, copied from the 1.0.11 wheel:
    - `weighted_boxes_fusion(boxes_list, scores_list, labels_list, weights=None, iou_thr=0.55, skip_box_thr=0.0, conf_type='avg', allows_overflow=False)`
    - `non_maximum_weighted(boxes_list, scores_list, labels_list, weights=None, iou_thr=0.55, skip_box_thr=0.0)`
    - `nms_method(boxes, scores, labels, method=3, iou_thr=0.5, sigma=0.5, thresh=0.001, weights=None)`
    - `nms(boxes, scores, labels, iou_thr=0.5, weights=None)`
    - `soft_nms(boxes, scores, labels, method=2, iou_thr=0.5, sigma=0.5, thresh=0.001, weights=None)`
    - `weighted_boxes_fusion_experimental(boxes_list, scores_list, labels_list, weights=None, iou_thr=0.55, skip_box_thr=0.0, conf_type='avg', allows_overflow=False, skip_checks=False)`
    - `weighted_boxes_fusion_3d`, `weighted_boxes_fusion_1d`, `weighted_boxes_fusion_rotated` and
      `weighted_boxes_fusion_quadrangle` take `*args, **kwargs` and forward to `ensemble_boxes`. The `ImportError`
      message is
      `"fastpipo.ensemble_boxes.<name> forwards to ensemble-boxes until FastPiPo <v0.5|v0.6>; install ensemble-boxes==1.0.11"`.
  - Behavior:
    - Input handling as the reference, vectorized: the prefilter, swap, clamp and zero-area skip of each function,
      with `int(label)` buckets for WBF and NMW and `np.unique` buckets for NMS and soft-NMS.
    - `exit()` cases raise `ValueError` with the reference text.
    - `warnings.warn` calls are reproduced with the same text and category; `print()` calls are not.
    - NaN/inf follow the design table: the check runs after the clamp and filter. Coordinates: NaN raises, ±inf is
      accepted. Scores: NaN/inf raise unless filtered by `skip_box_thr`. `weights`: NaN/inf raise. Parameters: NaN
      raises, ±inf is accepted. Forwarders do not check.
    - `soft_nms`, `nms` and `nms_method` with boxes that are not float32/float64 (float16, ints) run
      `_ensemble_fallback.nms_method(...)`. This is the reference algorithm in NumPy without numba, with numba's typing
      reproduced for method 3 (Task 1 probe 4), and the MIT notice if copied.
    - Return types and dtypes as the reference per function (Task 1).

- [ ] **Step 1: Write the tests.**
  - `test_ensemble_boxes_dropin.py`, all bit-exact against `ensemble_boxes` 1.0.11 with `assert_same`:
    - `test_eb_signatures_match`: `inspect.signature` is equal for all 6 implemented names.
    - `test_eb_wbf_matches[conf_type, n_models, weights, skip_box_thr, allows_overflow, out_of_range]` on
      `ensemble_lists(300, 3)` and `ensemble_lists(2000, 2)`.
    - `test_eb_nmw_matches`, `test_eb_experimental_matches[skip_checks]`.
    - `test_eb_soft_nms_matches[method in (1, 2), thresh, weights, dtype]`.
    - `test_eb_nms_matches[weights, dtype]`.
    - `test_eb_fallback_matches[dtype in (float16, int32), fn in (soft_nms, nms)]`.
    - `test_eb_reference_failures`: `conf_type="max"` in the experimental WBF raises `IndexError` in both libraries,
      and a label emptied by `skip_box_thr` raises `ValueError` in both.
    - Review Focus tests: `test_eb_zero_conf_cluster_matches`, `test_eb_empty_inputs_match`,
      `test_eb_float_labels_match`, `test_eb_input_containers_match`.
    - `test_eb_inf_accepted_matches`: ±inf coordinates, a `-inf` score filtered by `skip_box_thr`, `thresh=-np.inf`
      and `sigma=np.inf` all equal the reference.
    - `test_eb_forwarders_call_reference`: `weighted_boxes_fusion_rotated` returns the reference's result.
  - `test_ensemble_boxes_validation.py`:
    - `test_eb_nan_raises[fn, where]`: a NaN coordinate, a NaN or inf unfiltered score, NaN/inf weights, or a NaN
      parameter raise `ValueError` naming the argument.
    - `test_eb_unequal_lengths_raise`: raises `ValueError` with the reference text.
    - `test_eb_unknown_conf_type_raises`.
    - `test_eb_forwarder_without_reference`: with `ensemble_boxes` hidden through `monkeypatch.setitem(sys.modules, "ensemble_boxes", None)`,
      raises `ImportError` naming v0.5.
- [ ] **Step 2: Run them and see them fail.** Expected: `ModuleNotFoundError: fastpipo.ensemble_boxes`.
- [ ] **Step 3: Implement** `ensemble_boxes.py` and `_ensemble_fallback.py`.
- [ ] **Step 4: Run the new tests and the full suite.** Expected: pass. Then run
  `/tmp/np126/bin/python -m pytest` on `test_ensemble_boxes_dropin.py`, after installing the test requirements and
  fastpipo into the NumPy 1.26 venv from Task 1. Expected: pass. This is the NEP 50 check before CI.
- [ ] **Step 5: Commit** `feat: fastpipo.ensemble_boxes drop-in for ensemble-boxes 1.0.11`.

---

### Task 6: supervision adapter and `merge_tiles`

**Files:**
- Modify: `python/fastpipo/supervision.py`, `python/fastpipo/_tiles.py`
- Create: `tests/python/golden/test_adapter_supervision_soft_wbf.py`
- Modify: `tests/python/test_merge_tiles.py`

**Interfaces:**
- Consumes: `fpp.soft_nms`, `fpp.weighted_boxes_fusion`, `_fast_path`, `_delegate`.
- Produces:
  - `fastpipo.supervision.with_soft_nms(detections, sigma=0.5, class_agnostic=False, score_threshold=None)`.
    - It returns a copy with the decayed confidence (dtype as supervision), filtered by `> score_threshold` when it
      is given.
    - Mask and OBB detections delegate to supervision.
    - ±inf in `xyxy` or `confidence` delegates; NaN raises `ValueError`.
  - `fastpipo.supervision.box_soft_non_max_suppression(predictions, sigma=0.5, overlap_metric=OverlapMetric.IOU)` and
    `box_weighted_box_fusion(predictions, iou_threshold=0.5, overlap_metric=OverlapMetric.IOU, num_models=None)`.
    - Same signatures, validation and outputs as supervision. `overlap_metric` is accepted as an enum or a string.
    - The soft-NMS array function also delegates on ±inf and raises on NaN.
  - `fpp.merge_tiles(..., method="soft_nms" | "wbf", sigma=0.5, num_models=None)`.
    - supervision semantics only; the sahi semantics raise `ValueError` naming supervision.
    - Rows are shifted as `InferenceSlicer` does.
    - The return type is `SoftNmsResult` for `"soft_nms"` and `FusionResult` for `"wbf"`.
    - `threshold` maps to `iou_threshold` for WBF.

- [ ] **Step 1: Write the tests.**
  - `test_adapter_supervision_soft_wbf.py`:
    - `test_with_soft_nms_matches[dtype, agnostic, score_threshold]` against `Detections.with_soft_nms` on clustered
      detections: `xyxy`, `confidence`, `class_id` and `data` equal.
    - `test_soft_nms_array_matches`, `test_wbf_array_matches[num_models, with_class]` against supervision.
    - `test_with_soft_nms_inf_delegates`: an inf box gives the same result as supervision.
    - `test_with_soft_nms_nan_raises`.
    - `test_with_soft_nms_mask_delegates`.
  - `test_merge_tiles.py` additions:
    - `test_merge_tiles_soft_nms_matches_slicer`: `InferenceSlicer(overlap_filter=NONE)` on recorded synthetic slices,
      then `sv.box_soft_non_max_suppression`, equals `merge_tiles(method="soft_nms")`.
    - `test_merge_tiles_wbf_matches_slicer`: the same with `sv.box_weighted_box_fusion`.
    - `test_merge_tiles_soft_wbf_sahi_raises`.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement** the adapter functions and the `merge_tiles` methods.
- [ ] **Step 4: Run the new tests and the full suite.** Expected: pass.
- [ ] **Step 5: Commit** `feat: supervision soft-NMS/WBF adapter and merge_tiles soft_nms/wbf`.

---

### Task 7: Benchmarks

**Files:**
- Create: `benchmarks/python/bench_v0_4.py`, `benchmarks/python/summarize_v0_4.py`
- Create: `benchmarks/results/v0.4/v0_4.json`, `benchmarks/results/v0.4/README.md`

**Interfaces:**
- Consumes: everything above; `bench_common` timing helpers; `~/datasets/VisDrone2019-DET-val`,
  `~/datasets/models/visdrone-yolo26n.pt` (never committed).

- [ ] **Step 1: Write `bench_v0_4.py`** with `--repeats`, `--e2e-repeats` and `--out`. It covers three levels.
  - Kernel: the core calls.
  - Full postprocess:
    - every `fastpipo.ensemble_boxes` function against `ensemble_boxes`, with numba warmed up by one untimed call;
    - `fastpipo.supervision` soft-NMS/WBF against supervision.
    - Sizes are 500, 1k, 2k and 5k on `ensemble_lists` and `clustered`, plus 20k where the reference finishes in under
      60 s; otherwise "skipped (reference > 60 s)".
  - End to end:
    - TTA on the 8 densest VisDrone val images: the original, a horizontal flip and a 1.25× scale with
      `visdrone-yolo26n.pt`, conf 0.1. Boxes are normalized, then fused with `fastpipo.ensemble_boxes.weighted_boxes_fusion`
      against `ensemble_boxes`.
    - `InferenceSlicer(overlap_filter=NONE)` plus `with_soft_nms` or `merge_tiles(method="wbf")` against supervision.
  - It reports median and p95, raw box counts, machine, library versions, torch 2.11.0 and thread count.
- [ ] **Step 2: Run it** with
  `python benchmarks/python/bench_v0_4.py --repeats 11 --e2e-repeats 7 --out benchmarks/results/v0.4/v0_4.json`.
  Expected: it finishes. Every timed FastPiPo result was checked equal to the reference before it was timed; the
  script asserts this.
- [ ] **Step 3: Write `summarize_v0_4.py`.** It renders the README tables from the JSON. Run it. In the README, state
  the limits: there is no speed gate, the numbers come from a single machine, and the TTA recipe is described.
- [ ] **Step 4: Commit** `bench: v0.4 soft-NMS/WBF/ensemble-boxes at three levels`.

---

### Task 8: Docs, decisions and version 0.4.0

**Files:**
- Modify: `docs/semantics.md` (final sections and the documented differences: tie order, `exit()`, NaN/inf),
  `docs/architecture.md`, `docs/decisions.md`, `README.md`, `CHANGELOG.md`, `pyproject.toml`,
  `python/fastpipo/__init__.py`, `src/bindings/module.cpp` (`version`), `CITATION.cff` (version only),
  `.kiro/steering/product.md`, `.kiro/steering/structure.md`

- [ ] **Step 1: Add the decision rows** (2 Dec 2026), as the design's "Docs" list says:
  - the version split, with the roadmap v0.5–v0.8 and the 3D/1D scope extension;
  - `exit()` to `ValueError`;
  - the NaN/inf rule;
  - `exp` in NumPy;
  - forwarding;
  - the `semantics` default;
  - the NumPy fallback;
  - the `Fraction` path in FastPiPo;
  - matching deterministic tie orders.
- [ ] **Step 2: Update the steering files.**
  - `product.md`: the roadmap line, the scope (soft-NMS, WBF, NMW, ensemble-boxes adapter), and the selling-point
    numbers from Task 7 with their limits.
  - `structure.md`: the new files.
- [ ] **Step 3: Update README and CHANGELOG.** The README gets a drop-in example
  (`import fastpipo.ensemble_boxes as ensemble_boxes`), a supervision example and the Task 7 numbers with their limits.
  Add a CHANGELOG entry `0.4.0 (unreleased)`. Bump the version to 0.4.0 in `pyproject.toml`, `__init__.py`, the
  binding and `CITATION.cff`, leaving `date-released` as it is.
- [ ] **Step 4: Run the full verification.** Rebuild; run the C++ tests, an ASan/UBSan build of the C++ tests
  (`-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined"`), and the full Python suite. Run
  `python -c "import fastpipo; print(fastpipo.__version__)"`. Expected: all pass, and the version prints `0.4.0`.
- [ ] **Step 5: Commit** `release: prepare 0.4.0 (unreleased; held with 0.3.0)`. No tag.
