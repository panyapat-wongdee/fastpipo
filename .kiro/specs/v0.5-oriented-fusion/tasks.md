# Implementation plan: v0.5 — rotated and quadrangle WBF, oriented soft-NMS

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` / `_quadrangle` and supervision's oriented soft-NMS
(`fpp.soft_nms` on corners, `fastpipo.supervision`, `merge_tiles(method="soft_nms")`) reproduce ensemble-boxes 1.0.11
and supervision 0.32.3 bit for bit; version 0.5.0, not released.

**Architecture:** Approach A of the design.
- Python drives the per-box loop of each label.
- C++ holds a stepwise fusion state. The state does candidate search and the reference prefilter, clips with the
  ensemble polygon rule, and keeps the member sums and the float32 fused rows.
- NumPy runs every reference call that uses a transcendental function or `np.dot`, in this split:
  - **Once per input box:** the rotated input corners (`rotated_box_corners`), the radii and `order_quadrangle`.
  - **Once per join:** the rotated alignment, the corners of the fused box and `order_quadrangle` of the fused box.
- Oriented soft-NMS is v0.4's supervision path with the v0.3 OBB IoU, kept in float64.

**Tech Stack:** C++17, nanobind, Catch2, Python 3.10+, NumPy 1.26/2.x, pytest, hypothesis; references
`ensemble-boxes==1.0.11`, `supervision==0.32.3` (already pinned).

**Spec:** `.kiro/specs/v0.5-oriented-fusion/design.md` (approved 2 Dec 2026). Read it before every task, especially
"Reference behavior" and "Exactness plan". Where the spec and the installed reference code disagree, the code wins: fix
the spec in the same commit.

## Global Constraints

- Environment: `~/miniforge3/envs/fastpipo-spike/bin/python` (prepend its `bin` to `PATH`; the system cmake is 3.16).
  NumPy 1.26 check: venv `/tmp/np126`. Install there with `pip install --no-build-isolation .`, not editable.
- Rebuild after C++ changes: `python -m pip install -e . --no-build-isolation -q`.
- C++ tests:
  `cmake -S . -B build/cpp -DFASTPIPO_BUILD_TESTS=ON -DFASTPIPO_BUILD_PYTHON=OFF && cmake --build build/cpp -j && ctest --test-dir build/cpp --output-on-failure`.
- Full Python suite: `python -m pytest -q -p no:cacheprovider tests/python`. It must pass after every task that changes
  code.
- Keep existing tests unchanged. The only allowed edits are the tests that assert the v0.5 forwarding or the
  "before v0.5" text, listed in the tasks:
  - `test_ensemble_boxes_validation.py::test_eb_forwarder_without_reference`
  - `golden/test_ensemble_boxes_dropin.py::test_eb_forwarders_call_reference`
  - `golden/test_ensemble_boxes_dropin.py::test_eb_forwarder_signatures_match` (if it lists the v0.5 names)
  - `test_wbf_cases.py:64`
  - `test_soft_nms_cases.py:78`
  - the version assert
- Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. Never change
  git config, push or tag. Check the diff for secrets.
- Core C++ includes no Python headers. `-ffp-contract=off` stays PUBLIC.
- No `cos`, `sin`, `atan2`, `log`, `exp`, `hypot` or `pow` in C++ for any value that reaches a result or a decision.
  Exceptions: a conservative bound used only to build a candidate superset (it must be widened by a relative 1e-9 and
  an absolute 1e-12), and the C++ test oracles.
- Golden comparisons: `np.array_equal` with dtype checked, no tolerance. Scores are distinct per label where the
  reference sorts unstably; otherwise use `assert_same_modulo_ties` (`tests/python/golden/ensemble_reference.py`).
- Copying ensemble-boxes or supervision code is allowed only with its MIT notice at the top of the file that holds it.
  `fastpipo/ensemble_boxes.py` already carries the ensemble-boxes notice.
- Model weights and dataset images are never committed. English only. Add only the tests listed here.

## Review Focus

1. **Angles at the ±90° wrap and near-square boxes.**
   - Inputs at -89.9° and 89.9° must fuse to near -90°, not 0°.
   - Near-square boxes predicted 90° apart take the swap branch.
   - `wrap_angle` uses floored `%`, so a C++ `fmod` gives the wrong sign.

   Pinned in Task 4: `test_rotated_wrap_and_swap_matches`.
2. **Clamped and degenerate input.**
   - `w > sqrt(2)`, `cx < 0`, `w < h`, `w * h == 0` after clamping.
   - A quadrangle with all four points on a line, or two equal points.

   The warnings and the skipped rows must match the reference message by message. Pinned in Task 4
   (`test_rotated_clamp_warnings_match`) and Task 5 (`test_quad_degenerate_matches`).
3. **`iou_thr` ≤ 0 and touching boxes.**
   - The reference prefilter (strict circle or AABB) decides candidates, not the IoU.
   - With `iou_thr=-1`, any prefilter-passing cluster with IoU 0 wins, and a non-passing one never does.

   Pinned in Tasks 4 and 5 (`test_*_negative_threshold_matches`).
4. **The weights' own dtype** (float32, int, float16 weights), through `float(score) * weights[t]`, which follows NEP 50
   on NumPy 2 and value-based casting on 1.26. Reuse v0.4's `_row_scores` and `_weights_array`. Pinned in Tasks 4 and 5
   (`test_*_weight_dtypes_match`). Both NumPy versions run it in CI.
5. **Oriented `Detections` that must still delegate.** Masks, float16 corners, non-integer class ids, inf corners. Also
   `class_agnostic=True` with `class_id=None`, which must take the fast path. Pinned in Task 6
   (`test_with_soft_nms_obb_delegation_matrix`).

---

### Task 1: Step 0 probe, timing prototype and exact rules

**Files:**
- Create: `benchmarks/python/v0_5_step0.py`, `benchmarks/results/v0.5_step0/{step0.json,README.md}`
- Modify: `.github/workflows/ci.yml` (probe step in `test` and `test-arm`), `docs/semantics.md` (new section
  "v0.5 reference rules")

**Interfaces:**
- Produces:
  - `python benchmarks/python/v0_5_step0.py [--probe NAME ...] [--out PATH]`, which exits non-zero if any probe fails.
  - The probe names: `vectorize`, `sum8`, `axis0`, `floor_mod`, `sv_operands`, `timing`. `timing` reports only and
    never fails.
  - The rules written into `docs/semantics.md`. Later tasks follow them.

- [ ] **Step 1: Write the probes,** following `v0_4_step0.py` (same `versions()`, `PROBES` dict, JSON layout):
  - `vectorize`:
    - For 200,000 random rows (angles in [-180, 180], w/h in [0, 1.5], plus exact multiples of 45° and ±90°),
      compare the reference `rotated_box_corners(*row)` with a vectorized NumPy form.
    - Also compare `np.hypot(w, h) / 2.0` on the whole array and on length-1 arrays.
    - Also compare `order_quadrangle(pts)` per box with a vectorized form (one `arctan2` over `(n, 4)`, then argsort
      per row).
    - Fail on any bit difference.
    - Record, per function, whether the vectorized form may be used.
  - `sum8`: `((np.roll(p, -k, axis=0) - r) ** 2).sum()` against a hand-written pairwise sum of 8,
    `((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7))`. If that fails, find the order that matches.
  - `axis0`: `np.add.reduce(pts, axis=0)` on `(4, 2)` against `((p0+p1)+p2)+p3`.
  - `floor_mod`: Python `float % 180` and `np.float64 % 180` against a C-style
    `m = fmod(a, b); if m and (m < 0) != (b < 0): m += b`. Run it on 10^6 values including ±0, ±90, ±180 and
    huge values.
  - `sv_operands`: for `oriented_box_iou_batch(a, a)[i, j]`, check which operand is the subject of v0.3's
    `_core._obb_metric_f64(subject, clip, ...)` and whether the matrix is bit-symmetric.
  - `timing`:
    - A pure-Python prototype of approach A for rotated and quadrangle: the per-box NumPy calls in their per-box form,
      with the C++ steps stubbed by the reference's own Python helpers. Time it against the reference on
      `ensemble_lists`-style oriented data with 1,000, 3,000 and 10,000 boxes per call.
    - Report the share of time per part, the NumPy calls and the stubbed parts, so that the expected speedup after
      C++ is known.
- [ ] **Step 2: Run** `python benchmarks/python/v0_5_step0.py --out benchmarks/results/v0.5_step0/step0.json` on NumPy
  2.x and `/tmp/np126/bin/python ... --probe vectorize --probe sum8 --probe axis0 --probe floor_mod --probe sv_operands`
  on 1.26. Expected: exit 0 on both.
- [ ] **Step 3: Go/no-go.** Write `benchmarks/results/v0.5_step0/README.md` with the probe results and the timing
  estimate.
  - If the estimate for a function is not faster than the reference at all, stop and report to the developer.
  - Under 2×, report it and continue (design, "Step 0").
- [ ] **Step 4: Write "v0.5 reference rules"** in `docs/semantics.md`. Cover:
  - the clip operand order (cluster box is the subject, new box is the clip polygon);
  - the area formulas;
  - the sum orders found;
  - floor-mod;
  - which NumPy calls run vectorized and which per box (plan B);
  - the operand order for oriented soft-NMS.
- [ ] **Step 5: Add the CI step** `python benchmarks/python/v0_5_step0.py --probe vectorize --probe sum8 --probe axis0 --probe floor_mod --probe sv_operands`
  to the `test` and `test-arm` jobs, after the v0.4 probe step.
- [ ] **Step 6: Commit** `step0: v0.5 probes (vectorized trig, sum order, floor mod, supervision operands) and timing`.

### Task 2: Ensemble polygon geometry (C++)

**Files:**
- Create: `include/fastpipo/geometry/eb_polygon.hpp`, `tests/cpp/test_eb_polygon.cpp`,
  `tests/python/golden/test_eb_polygon_golden.py`
- Modify: `tests/cpp/CMakeLists.txt`, `src/bindings/module.cpp` (test hook only)

**Interfaces:**
- Produces (header-only, `namespace fastpipo::eb`):
  - `struct Pt { double x, y; };`
  - `void clip(const Pt* subject, std::size_t ns, const Pt* clip, std::size_t nc, std::vector<Pt>& out, std::vector<Pt>& scratch);`
    This is the reference's `polygon_clip`. The first argument is the subject.
  - `double polygon_area(const Pt* pts, std::size_t n);` computes `abs(sum)/2.0`, and returns 0.0 for `n < 3`.
  - `double rotated_iou(const Pt* a, double wa, double ha, const Pt* b, double wb, double hb, std::vector<Pt>& out, std::vector<Pt>& scratch);`
    Here `a` is the cluster box and `b` the new box.
  - `double quad_iou(const Pt* a_ordered, double area_a, const Pt* b_ordered, double area_b, ...);`
  - binding `_core._eb_iou(kind: int, a: (4,2) f64, b: (4,2) f64, wa, ha, wb, hb) -> float`, for tests only.

- [ ] **Step 1: Write the failing golden test.**
  `test_eb_polygon_golden.py::test_eb_iou_matches_reference[rotated|quadrangle]`:
  - Inputs: 20,000 random pairs, plus identical boxes, shared edges, one box inside the other, and collinear
    near-degenerate edges where `abs(det) < 1e-12` triggers.
  - Corners come from the reference helpers.
  - Assert `_core._eb_iou(...) == bb_intersection_over_union_*` exactly (`==` on Python floats, NaN not expected).
- [ ] **Step 2: Run** `pytest tests/python/golden/test_eb_polygon_golden.py -q`. Expected: FAIL
  (`AttributeError: _eb_iou`).
- [ ] **Step 3: Implement the header.** Follow `polygon_clip` operation by operation, with the formulas in
  `docs/semantics.md` "v0.5 reference rules":
  - the `first_inside` reuse on the closing point;
  - `line_intersection` with `b1 = ax - B.x`, `c1 = a1*ax + b1*ay`, and `x = (b2*c1 - b1*c2)/det`;
  - the inside test `edge_dx*(Q.y-ay) - edge_dy*(Q.x-ax) >= 0`;
  - early return on an empty output.

  `scratch` holds the working list, so that no heap allocation happens per pair after warm-up.
- [ ] **Step 4: Write the Catch2 tests** in `test_eb_polygon.cpp`:
  - unit squares overlapping by half give IoU 1/3 exactly;
  - disjoint boxes give 0;
  - the degenerate-det path returns `p`;
  - areas for `n = 0, 1, 2`.

  Add the file to `tests/cpp/CMakeLists.txt`.
- [ ] **Step 5: Run** the C++ tests and the golden test. Expected: PASS.
- [ ] **Step 6: Commit** `feat: ensemble-boxes polygon clipping rule (C++), bit-exact against 1.0.11`.

### Task 3: Oriented soft-NMS core and `fpp.soft_nms` on corners

**Files:**
- Modify: `include/fastpipo/algorithms/soft_nms.hpp`, `src/core/soft_nms.cpp`, `src/bindings/module.cpp`,
  `python/fastpipo/_soft_nms.py`, `tests/python/test_soft_nms_cases.py:78`
- Test: `tests/python/golden/test_soft_nms_obb_golden.py`, `tests/cpp/test_soft_nms.cpp`

**Interfaces:**
- Consumes: v0.3 `ObbGeometry` and its pair search (as in `run_obb`); v0.4 `sv_decay_sum`.
- Produces:
  - `PairList<double> sv_obb_overlap_pairs(const T* corners, const std::int64_t* class_ids, std::size_t n, int metric)`,
    float64 values, with the operand order from Task 1.
  - `sv_decay_sum` overloaded for `PairList<double>`, which sums in float64 in the reference's row order.
  - bindings `_core.sv_obb_pairs_f32/_f64(corners, class_ids|None, metric) -> (i, j, value)`.
  - `fpp.soft_nms(boxes (N,4,2), ...)` with `semantics="supervision"` only. It returns `SoftNmsResult` with float64
    scores.

- [ ] **Step 1: Write the failing tests:**
  - `test_soft_nms_obb_golden.py::test_obb_soft_nms_matches_supervision[f32|f64][iou|ios][classes|agnostic]`
    on `obb_clustered(n)` for n in (50, 500, 3000). Use `distinct_scores`. Compare
    `fpp.soft_nms(corners, scores, cls, sigma=s).scores` against `sv.oriented_box_soft_non_max_suppression(predictions, corners, sigma=s, overlap_metric=...)`
    with dtype checked, for `s` in (0.1, 0.5, 2.0).
  - `test_soft_nms_cases.py::test_obb_soft_nms_ensemble_semantics_raises`: `semantics="ensemble_boxes"` with corners
    raises `ValueError` whose message contains `"ensemble-boxes has no oriented soft-NMS"`.
  - The v0.5 `NotImplementedError` test at line 78 changes to this new test. Say so in the commit.
- [ ] **Step 2: Run them.** Expected: FAIL (`NotImplementedError`).
- [ ] **Step 3: Implement the C++ pairs.** Use the v0.3 grid over corner envelopes, and the v0.3 metric with the probed
  operand order.
- [ ] **Step 4: Implement the C++ decay sum.** Use float64 summation in rank order, as `_soft_nms_decay_from_iou_matrix`
  sums `ious**2` along axis 0. Add a Catch2 case comparing it with a brute-force float64 matrix sum.
- [ ] **Step 5: Implement `fpp.soft_nms` on corners** in `_soft_nms.py`:
  - Score dtype: `np.result_type(s.dtype, np.float64)`.
  - Corner validation as in v0.3 `_obb.py`.
  - Tie rule: FastPiPo's rule on the corner envelope.
  - Call `np.exp` once.
  - `method != "gaussian"` raises the same `ValueError` as HBB.
- [ ] **Step 6: Run** the new tests, the C++ tests and the full suite. Expected: PASS.
- [ ] **Step 7: Commit** `feat: oriented soft-NMS (supervision semantics) on corners`.

### Task 4: Stepwise fusion state and `weighted_boxes_fusion_rotated`

**Files:**
- Create: `include/fastpipo/algorithms/oriented_fusion.hpp`, `src/core/oriented_fusion.cpp`,
  `python/fastpipo/_oriented_fusion.py`, `tests/cpp/test_oriented_fusion.cpp`,
  `tests/python/golden/test_wbf_rotated_golden.py`, `tests/python/property/test_oriented_fusion_index.py`
- Modify: `src/bindings/module.cpp`, `CMakeLists.txt` (new source), `python/fastpipo/ensemble_boxes.py`,
  `benchmarks/datasets/synthetic.py`, `tests/python/test_ensemble_boxes_validation.py:73`,
  `tests/python/golden/test_ensemble_boxes_dropin.py` (forwarder tests: drop the two v0.5 names)

**Interfaces:**
- Consumes: Task 2's `eb::rotated_iou`. From v0.4: `_row_scores`, `_weights_array`, `_length_check`,
  `_CLAMP_WARNINGS` style, `_eb_rescale`, `_tie_order` and `_eb_check_conf_type`.
- Produces:
  - C++ `class EbOrientedFusion` (`namespace fastpipo`):
    - `EbOrientedFusion(EbShape shape, const double* rows, std::size_t n, std::size_t row_width, const double* clip_corners, const double* radius)`.
      - `shape` is `Rotated` or `Quadrangle`.
      - `rows` is `n × row_width` float64 in visiting order, with width 9 or 12.
      - `clip_corners` is `n×4×2`: the corners the reference passes as the new box.
      - `radius` is the per-row NumPy radius for rotated and `nullptr` for quadrangle.
    - `std::int64_t match(std::size_t j, double best_iou)` returns the cluster index or -1, with the reference rule:
      reference prefilter (strict), then label, then `iou > best`, first maximum, clusters in creation order.
    - `void open(std::size_t j)` starts a cluster with the unrounded row.
    - `void join_rotated(std::int64_t k, std::size_t j, double bw, double bh, double bangle, double* fused_out /*9*/)`
      - adds the score-weighted sums in member order;
      - writes the float32-rounded row `[label, conf/len (or max), wsum, -1, cx, cy, w, h, angle]` as float64,
        after le90 renormalization with floor-mod `wrap_angle`.
    - `void join_quad(std::int64_t k, std::size_t j, double* fused_out /*12*/)`:
      - computes the cyclic shift against the first member with the probed 8-element sum order and the first minimum;
      - accumulates `box[4:] += b1*aligned` in float32, rounding on every add;
      - divides by conf.
    - `void set_geometry(std::int64_t k, const double* corners8, double radius_or_area)`.
    - `result()` returns the rows (`k × row_width`) and the member CSR (`indptr`, `indices` into visiting order).
  - binding `_core.EbOrientedFusion` with the same methods (each one call; GIL kept, steps are short).
  - `_oriented_fusion.rotated_label(rows, conf_type) -> (rows_out, indptr, indices)` and
    `_oriented_fusion.wbf_rotated(boxes_list, scores_list, labels_list, weights, iou_thr, skip_box_thr, conf_type, allows_overflow)`.
  - `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` with the reference signature.
  - `synthetic.ensemble_rotated_lists(n_per_model, n_models=3, num_classes=3, seed=0, jitter=0.02, out_of_range=False, dtype=np.float64)`.
    It returns lists in `(cx, cy, w, h, angle_deg)`, with angles spanning [-180, 180) and some `w < h`.

- [ ] **Step 1: Write the failing golden tests** in `test_wbf_rotated_golden.py` (reference
  `ensemble_boxes.weighted_boxes_fusion_rotated`; compare all three outputs with dtype; distinct scores):
  - `test_rotated_matches[conf_type][allows_overflow][f32|f64]` on `ensemble_rotated_lists(300)` and `(2000)`, with
    weights `[2, 1, 1]`, `skip_box_thr` in (0.0, 0.2), and `iou_thr` in (0.1, 0.55, 0.9).
  - `test_rotated_wrap_and_swap_matches`: hand-built inputs at ±89.9°, 179°, -181°, and squares 90° apart.
  - `test_rotated_clamp_warnings_match`: the same `str(w.message)` list under `warnings.simplefilter("always")`, and
    the same outputs, for `cx<0`, `w>sqrt(2)`, `w<0` and zero area.
  - `test_rotated_negative_threshold_matches`: `iou_thr=-1.0`, using touching and far-apart boxes.
  - `test_rotated_weight_dtypes_match[float32|int32|float16]`.
  - `test_rotated_empty_matches`: all models empty or all filtered. The reference returns `np.zeros((0, 5))`,
    `np.zeros((0,))`, `np.zeros((0,))`.
- [ ] **Step 2: Run them.** Expected: FAIL. Each test first asserts that the function is FastPiPo's own, not the
  forwarder (`fpp_eb.weighted_boxes_fusion_rotated.__doc__` does not start with `"Forwards to"`), so the test fails even
  though the forwarder returns the reference's own result.
- [ ] **Step 3: Implement the C++ state.**
  - The candidate index is the builder's call. It must return a superset of the clusters that pass the reference
    prefilter, and it needs no brute-force branch: the reference prefilter decides membership for every threshold.
  - For rotated, bound each cluster by `[cx ± r]`. Use the conservative C++ radius widened by the Global Constraints
    margin, and update it on join.
  - Then apply the exact strict circle test with the NumPy radius.
  - Write the Catch2 cases in `test_oriented_fusion.cpp`:
    - `match` against a brute-force loop over all clusters, on random rows;
    - `join_rotated` sums against a hand-computed two-member case;
    - `join_quad` with the cyclic shift for all four shifts.
- [ ] **Step 4: Implement `_oriented_fusion.py`:**
  - **Prefilter.** Run in the reference's per-box order, with the warning text and counts from
    `prefilter_boxes`. Do the le90 normalization with Python floats. Score with `_row_scores`. Group labels in
    first-seen order. Order within a label by FastPiPo's tie rule in place of `argsort()[::-1]`.
  - **Per-box NumPy.** The clip corners and radii, vectorized or per box as Task 1 recorded.
  - **Loop.**
    - `k = state.match(j, iou_thr)`.
    - If `k == -1`, call `open(j)` and `set_geometry` with the row's own corners and radius.
    - Otherwise:
      - compute the reference's `align_to_reference` in NumPy scalars against the cluster's first member;
      - call `join_rotated`;
      - compute `rotated_box_corners(*fused[4:9])` and `np.hypot(fused[6], fused[7]) / 2.0` in the reference's per-box
        form;
      - call `set_geometry`.
  - **Rescale and sort.** Call `_eb_rescale`, then sort the output with `_tie_order`.
- [ ] **Step 5: Wire it in.** Replace the forwarder in `ensemble_boxes.py`, with the reference's input checks
  (`exit()` → `ValueError` with the same text; weights length `print`). Update the module docstring.
  - Edit the three forwarder tests to cover only `_3d`/`_1d`. Say so in the commit message.
- [ ] **Step 6: Write the property test** `test_oriented_fusion_index.py::test_match_equals_brute_force` (hypothesis,
  rotated and quadrangle). For every step, `state.match` equals a brute-force Python loop over all clusters with the
  reference prefilter and `_core._eb_iou`.
- [ ] **Step 7: Run** the new tests, the C++ tests and the full suite on NumPy 2.x. Run the rotated golden tests on
  `/tmp/np126`. Expected: PASS.
- [ ] **Step 8: Commit** `feat: weighted_boxes_fusion_rotated on FastPiPo (stepwise fusion state, NumPy trig per join)`.

### Task 5: `weighted_boxes_fusion_quadrangle`

**Files:**
- Modify: `python/fastpipo/_oriented_fusion.py`, `python/fastpipo/ensemble_boxes.py`,
  `benchmarks/datasets/synthetic.py`
- Test: `tests/python/golden/test_wbf_quadrangle_golden.py`

**Interfaces:**
- Consumes: Task 4's `EbOrientedFusion` (`Quadrangle`, `join_quad`, `set_geometry`); Task 2's `eb::quad_iou`.
- Produces:
  - `_oriented_fusion.wbf_quadrangle(...)` with the same parameters as `wbf_rotated`.
  - `fastpipo.ensemble_boxes.weighted_boxes_fusion_quadrangle`.
  - `synthetic.ensemble_quad_lists(...)`, with the same parameters as `ensemble_rotated_lists`. It returns `(n, 8)`
    rows made from rotated rectangles and mildly skewed quads, with the corner start and winding varied per model.

- [ ] **Step 1: Write the failing golden tests:**
  - `test_quad_matches[conf_type][allows_overflow][f32|f64]`
  - `test_quad_degenerate_matches` (collinear points, repeated points, zero area after clamp; warnings as in Task 4)
  - `test_quad_negative_threshold_matches`
  - `test_quad_weight_dtypes_match`
  - `test_quad_empty_matches`

  All are against `ensemble_boxes.weighted_boxes_fusion_quadrangle`, with the same module check first.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement the quadrangle path:**
  - **Prefilter.** Clamp each coordinate with its warning, call `order_quadrangle` (per Task 1), test
    `polygon_area == 0.0` with the reference function on the ordered points, and use the ordered rows.
  - **Per-box NumPy.** The clip corners are `order_quadrangle(row[4:12])`. The reference reorders the new box on every
    IoU call.
  - **Per join.** `join_quad`, then `order_quadrangle(fused[4:12])`, its `polygon_area`, and `set_geometry`.
  - **Candidates.** The prefilter is the strict AABB of the fused row's raw vertices, not the ordered ones.
- [ ] **Step 4: Wire it in.** Replace the forwarder, and remove it from the forwarder list tests (already edited in
  Task 4).
- [ ] **Step 5: Run** the new tests and the full suite on NumPy 2.x, and the quadrangle golden tests on `/tmp/np126`.
  Expected: PASS.
- [ ] **Step 6: Commit** `feat: weighted_boxes_fusion_quadrangle on FastPiPo`.

### Task 6: supervision adapter and `merge_tiles(method="soft_nms")` on corners

**Files:**
- Modify: `python/fastpipo/supervision.py`, `python/fastpipo/_tiles.py`, `python/fastpipo/_fusion.py` (message only),
  `tests/python/test_wbf_cases.py:64`
- Test: `tests/python/golden/test_adapter_supervision_obb_soft.py`

**Interfaces:**
- Consumes: Task 3's `fpp.soft_nms` on corners.
- Produces:
  - `fastpipo.supervision.oriented_box_soft_non_max_suppression(predictions, oriented_boxes, sigma=0.5, overlap_metric="IOU") -> np.ndarray`.
  - `with_soft_nms` fast path for OBB.
  - `merge_tiles(..., method="soft_nms")` for `(N, 4, 2)`.
  - The message for `(N, 4, 2)` in `weighted_boxes_fusion`, `non_maximum_weighted` and `merge_tiles(method="wbf")`
    becomes `"oriented boxes (N, 4, 2) are not supported by <name>: neither reference defines oriented WBF on corners"`.

- [ ] **Step 1: Write the failing tests:**
  - `test_with_soft_nms_obb_matches[agnostic][score_threshold]` against `Detections.with_soft_nms` on OBB
    detections built from `obb_clustered`. Compare the whole `Detections` (xyxy, confidence, class_id, data), with
    dtypes.
  - `test_array_dropin_obb_matches` against `sv.oriented_box_soft_non_max_suppression`, including its validation
    errors: same exception type for wrong shapes.
  - `test_with_soft_nms_obb_delegation_matrix`: mask, float16 corners, float class ids, inf corners. Spy on
    supervision to check that these delegate, and that the outputs equal supervision's.
    `class_agnostic=True, class_id=None` takes the fast path.
  - `test_merge_tiles_soft_nms_obb_matches_slicer` against `InferenceSlicer(overlap_filter=NONE)` + supervision
    oriented soft-NMS on the concatenated detections.
  - `test_wbf_cases.py:64` keeps its `NotImplementedError` but matches the new message. Say so in the commit.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement the adapter.** Allow OBB in `_soft_fast_path`, with the same conditions as v0.3's OBB
  `with_nms`. Build predictions like `_build_nms_predictions` for the dtype. Add the array drop-in with
  `_validate_oriented_nms_inputs`'s checks and messages.
- [ ] **Step 4: Implement the `merge_tiles` branch.** Shift corners as the OBB methods already do, then call
  `soft_nms` on the corners. Update the three `NotImplementedError` messages.
- [ ] **Step 5: Run** the new tests and the full suite. Expected: PASS.
- [ ] **Step 6: Commit** `feat: supervision oriented soft-NMS adapter and merge_tiles soft_nms on corners`.

### Task 7: Benchmarks

**Files:**
- Create: `benchmarks/python/bench_v0_5.py`, `benchmarks/python/summarize_v0_5.py`,
  `benchmarks/results/v0.5/{v0_5.json,README.md}`
- Modify: `README.md` (benchmark table and limits)

**Interfaces:**
- Consumes: Tasks 3–6.

- [ ] **Step 1: Write `bench_v0_5.py`,** following `bench_v0_4.py`. It measures three levels:
  - **Kernel:** the C++ steps alone, the stepwise loop with NumPy calls excluded by timing the Python part separately,
    and the soft-NMS core.
  - **Full postprocess:** each drop-in against its reference, on synthetic sets of 1,000, 3,000 and 10,000 boxes per
    call. Report how the time splits between the per-box NumPy calls and the C++ steps.
  - **End to end:**
    - TTA with `yolo26n-obb`, using the original image, a horizontal flip and an extra scale. Run it on the 6 densest
      DOTA validation images from v0.3, at `max_det` 3000. Convert to the normalized rotated input (one scale,
      `max(w, h)`) and to quadrangles. Fuse with the drop-in against ensemble-boxes.
    - `InferenceSlicer(overlap_filter=NONE)` + `fpp.supervision.with_soft_nms` against the slicer +
      `Detections.with_soft_nms` on OBB.
- [ ] **Step 2: Run it** and write `benchmarks/results/v0.5/README.md`:
  - median and p95, raw box counts, machine and library versions, torch 2.11.0 and threads;
  - the limits, including a statement wherever a function is under 2× (design, "Step 0");
  - the DOTA license note as in v0.3.
- [ ] **Step 3: Update the README** tables with the numbers and limits.
- [ ] **Step 4: Commit** `bench: v0.5 three-level benchmarks (rotated/quadrangle WBF, oriented soft-NMS)`.

### Task 8: Docs, decisions and version 0.5.0

**Files:**
- Modify: `docs/semantics.md`, `docs/architecture.md`, `docs/decisions.md`, `.kiro/steering/{product,structure,tech}.md`,
  `CHANGELOG.md`, `pyproject.toml`, `src/bindings/module.cpp` (version), `python/fastpipo/__init__.py` (if it holds
  the version), the version test

- [ ] **Step 1: `docs/semantics.md`.** Add the rotated, quadrangle and oriented soft-NMS rules with their exceptions,
  and move the step 0 rules in.
- [ ] **Step 2: `docs/architecture.md`.** Describe the stepwise fusion state, what runs in NumPy per box and per join,
  and the ensemble polygon rule beside `ObbGeometry`.
- [ ] **Step 3: `docs/decisions.md` rows (dated the day of the commit):**
  - approach A;
  - the separate ensemble polygon geometry, amending the row "v0.4 scope and version split";
  - no native oriented WBF;
  - quadrangle needing per-join NumPy;
  - releasing under 2× with the number stated;
  - any plan-B calls from Task 1.
- [ ] **Step 4: Steering, README and CHANGELOG.**
  - `product.md`: roadmap (v0.5 implemented) and scope.
  - `structure.md`: the new files.
  - README: the drop-in list and the soft-NMS on corners.
  - `CHANGELOG.md`: `0.5.0 (unreleased, held together with 0.3.0 and 0.4.0)`.
- [ ] **Step 5: Version bump.** Set the version to 0.5.0 in `pyproject.toml` and `module.cpp`. Edit the version
  assert from `"0.4.0"` to `"0.5.0"`.
- [ ] **Step 6: Run everything:**
  - the C++ tests;
  - the ASan/UBSan build (`build/asan`);
  - the full suite on NumPy 2.x and on `/tmp/np126`.

  Expected: all pass. Skips are allowed only for missing ultralytics and the existing SAHI boundary conditions.
- [ ] **Step 7: Commit** `release: prepare 0.5.0 (unreleased; held with 0.3.0 and 0.4.0)`.
