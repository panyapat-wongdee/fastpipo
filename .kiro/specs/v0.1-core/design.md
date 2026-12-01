# Design: v0.1 — complete HBB merging, adapters, tests and CI

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

## Overview

v0.1 generalizes the day 1 core from one algorithm to three methods and two semantics, replaces the grid's overflow list with levels, and adds the adapters, tests, CI and docs around it. The public API keeps its shape: one function per method, arrays in and out, `semantics=` selects the reference.

```text
               Python API (fastpipo)                          adapters (lazy imports)
  nms() greedy_nmm() nmm() merge_tiles()   ──►  sahi.py: Fast{GreedyNMM,NMM,NMS}Postprocess, register()
            │  validation, dtype policy          supervision.py: with_nms(), with_nmm()
            ▼
  _core.run_f32 / run_f64  (nanobind, GIL released)
            ▼
  C++ core: buckets → rank → candidates (multi-level grid | brute force)
            → phase 1 (method) → phase 2 (semantics) → MergeResult<T>
```

## C++ core

### Types (`include/fastpipo/types.hpp`)

```cpp
enum class Metric { IoU, IoS };
enum class Method { Nms, GreedyNmm, Nmm };
enum class Semantics { Sahi, Supervision };
enum class PairSearch { Auto, Grid, BruteForce };

struct MergeOptions {
    Method method = Method::GreedyNmm;
    Semantics semantics = Semantics::Sahi;
    Metric metric = Metric::IoS;
    double threshold = 0.5;
    bool class_agnostic = false;
    PairSearch pair_search = PairSearch::Auto;
};

template <typename T> struct MergeResult { /* same fields as day 1 GreedyNmmResult */ };
template <typename T> using GreedyNmmResult = MergeResult<T>;   // kept for source compatibility
```

For NMS the result holds the kept rows (boxes, scores, classes as input), `keep`, and groups listing, per keeper, the boxes it suppressed first (in rank order), with `merged = 0`.

### Match policy (`include/fastpipo/geometry/hbb.hpp`)

Geometry stays as in day 1 and gains one function:

| Function | Used by | Rule |
| --- | --- | --- |
| `metric(i, j, m)` → T | sahi semantics, phase 1 | day 1 formula in T |
| `metric_sv(i, j, m)` → float | supervision semantics | same formula evaluated in double from the T values, then `static_cast<float>`; denominator ≤ 0 gives 0 |
| `metric64(a, b, m)` | sahi phase 2 | day 1 |

A small policy struct turns a metric into a decision, so the loops do not branch on semantics per pair:

| Semantics, method | Decision |
| --- | --- |
| sahi, any | `metric(i, j) >= T(thr)` |
| supervision, greedy NMM | `m32 >= float(thr) && m32 > 0` |
| supervision, NMS | `double(m32) > thr` |

Areas are `max(0, x2 - x1) * max(0, y2 - y1)` in every semantics, so inverted boxes have zero area (documented difference from supervision, which does not clamp).

When the decision can be true only for positive intersection (sahi with thr > 0, every supervision rule because `m32 > 0` or `> thr ≥ 0`), the grid is used; otherwise brute force.

### Shared driver (`src/core/merge.cpp`)

```text
merge<Geom, T>(boxes, scores, class_ids?, n, opts):
  1. buckets: stable group by class id ascending (or one bucket)
  2. per bucket: rank sort (day 1 key), copy boxes/scores/classes into rank order
  3. candidates(p): grid query (q > p, positive overlap superset) or brute force q = p+1..m-1
  4. phase 1 by method → per keeper an ordered member list (rank positions)
  5. phase 2 by (method, semantics) → output rows
  6. output order fix-ups by (method, semantics)
```

Explicit instantiation for `HbbGeometry<float>` and `HbbGeometry<double>`, as on day 1. Each method lives in its own header (`algorithms/nms.hpp`, `greedy_nmm.hpp`, `nmm.hpp`) as a phase 1 function on rank positions, so OBB can reuse them.

### Phase 1 per method

- **NMS** (both semantics): for p in rank order, skip if suppressed; keep p; for each candidate q with `!suppressed[q]` and decision(p, q): `suppressed[q] = true`, record q as suppressed by p.
- **Greedy NMM** (both semantics): day 1 loop with the semantics' decision. Members in rank order. For supervision this is exactly `_group_overlapping_box_arrays` on distinct-score input (top remaining box takes all remaining matches; members by descending score).
- **NMM** (sahi only): `owner[m] = -1`. For c in rank order: if `owner[c] < 0` then c is a new keeper (`owner[c] = c`); `k = owner[c]`. Collect candidates q with `owner[q] < 0`, decision(c, q), and dominance: `score[q] < score[c]` or (`score[q] == score[c]` and all four coordinates equal). Sort the collected positions by **input index** (not rank), append them to k's list, set `owner[q] = k`. Only unassigned boxes are claimed, and every box before c in rank order is already assigned, so candidates q > c are enough.

### Phase 2 per semantics

- **sahi** (greedy NMM and NMM): day 1 phase 2 unchanged (float64 grown box, re-check, drop on no match, class tie rule, max score).
- **supervision** (greedy NMM): every member merges. Box: min/max over the group in T. Score: if the group has one box, the input score; else `w = Σ area_i * score_i / Σ area_i` in double over keeper then members in rank order, `float(w)` if `Σ area_i > 0`, else the keeper's score; stored as T. Class: keeper's.
- **NMS**: output the kept rows unchanged.

### Output order

| Method, semantics | Order |
| --- | --- |
| greedy NMM, NMM (any) | buckets ascending, keepers in rank order (day 1) |
| NMS, sahi | `std::stable_sort` of all keepers by score descending over (bucket, rank) order, as `batched_nms` does |
| NMS, supervision | ascending input index (supervision returns a mask) |

### Multi-level grid (`include/fastpipo/spatial/grid.hpp`)

Day 2 finding: on `mixed_scale` at 20,000 boxes, greedy NMM with IoU takes 52 ms, against 10 ms for the same set without boxes larger than 500 px. The 18% of boxes in the overflow list each scan every later box. The fix keeps the day 1 grid's correctness argument and removes the overflow list.

- Eligibility, origin and the level-0 cell size `s0` (median width/height, grown until `cols × rows ≤ max(1, 4m)`) are as on day 1.
- Levels ℓ = 0..L−1 with cell size `s0 · 4^ℓ` (factor 4, chosen by measurement; factor 2 was 30% slower on uniform sets), origin shared. L is the smallest count for which the top level has one cell in each direction (cap 40).
- A box goes to the finest level ℓ where it covers at most 36 cells (measured; a 2 × 2 rule made queries slower). Each level stores its own boxes in CSR (counting pass, prefix sum, fill in ascending position order), with cell-index computation in double exactly as on day 1.
- Query for p: for every non-empty level, compute p's cell range at that level, visit those cells, take positions > p with `upper_bound`, deduplicate with the day 1 stamp array, and call the visitor.
- Correctness: if p and q share an interior point, the cell containing that point at q's level lies in q's cell range and in p's range at that level (floor of a monotone map), so q is visited. Results equal brute force.
- Size: level ℓ has at most `cells0 / 4^ℓ` cells plus a row and column, so total cells ≤ about 4/3 · 4m; each box is stored in at most 4 cells.
- IoU pruning (added after measuring `mixed_scale`): IoU ≤ min(area)/max(area), so with IoU and threshold t > 0 a pair whose area ratio is below 0.999·t cannot match. The grid stores each level's minimum and maximum box area, queries skip levels whose area range cannot contain a match, and candidates with a clearly too small or too large area are dropped before the metric. This only removes pairs that cannot match, so results are unchanged.
- Small buckets (m < 64) use brute force; results are identical by construction and tests force both paths.

Expected effect: a large box now visits the level-0 cells it covers (proportional to its area, which bounds the boxes it can overlap) instead of all later boxes; small boxes visit about 4 cells per non-empty level.

## Bindings

One entry per dtype: `_core.run_f32(method, semantics, boxes, scores, class_ids, metric, threshold, class_agnostic, pair_search)` and `run_f64`, returning the day 1 tuple. `greedy_nmm_f32/f64` stay as thin wrappers until the Python layer no longer uses them, then are removed (0.x). `_core.version()` returns `"0.1.0"`.

## Python layer

### Functions

```python
fpp.nms(boxes, scores, class_ids=None, *, threshold=0.5, metric="iou", class_agnostic=False, semantics="sahi") -> np.ndarray  # int64 keep
fpp.greedy_nmm(..., metric="ios", semantics="sahi" | "supervision") -> MergeResult
fpp.nmm(..., metric="ios", semantics="sahi") -> MergeResult
fpp.merge_tiles(..., method="greedy_nmm" | "nmm" | "nms", semantics="sahi" | "supervision") -> MergeResult
fpp.sahi.nms / greedy_nmm / nmm(predictions, ...)     # (N, 6) arrays
```

Defaults: NMS uses IoU (SAHI's `NMSPostprocess` and supervision default); merging uses IoS (`get_sliced_prediction` default), as on day 1.

`_check_options` gains the method and the supervision threshold range check; `semantics="supervision"` with `nmm` raises `ValueError`. `MergeResult` replaces `GreedyNmmResult` (alias kept).

### SAHI classes (`python/fastpipo/sahi.py`)

A private base `_FastPostprocess(match_threshold, match_metric, class_agnostic)` with `__call__` doing: short input pass-through, mask delegation to the matching SAHI class, one-pass array extraction (`p.bbox.box`), the FastPiPo call, and output building. Subclasses set the method and the SAHI class to delegate to:

| Class | Method | Output |
| --- | --- | --- |
| `FastGreedyNMMPostprocess` (day 2) | greedy NMM | original objects for unmerged keepers, new `ObjectPrediction` for merged ones |
| `FastNMMPostprocess` | NMM | same as above |
| `FastNMSPostprocess` | NMS | the kept input objects, in keep order |

`register()` saves and replaces the `GREEDYNMM`, `NMM`, `NMS` entries of `sahi.predict.POSTPROCESS_NAME_TO_CLASS` and returns the saved dict; `unregister(saved)` restores it. SAHI's low-confidence switch to NMS happens before the lookup, so it picks up `FastNMSPostprocess`.

### supervision adapter (`python/fastpipo/supervision.py`)

```python
def with_nmm(detections, threshold=0.5, class_agnostic=False, overlap_metric="IOU"): ...
def with_nms(detections, threshold=0.5, class_agnostic=False, overlap_metric="IOU"): ...
```

Steps for both:

1. `len(detections) == 0` → return it. Mask present, `ORIENTED_BOX_COORDINATES` in `detections.data`, or `xyxy` not float32/float64 (supervision keeps integer boxes as integers and uses exact integer areas) → call `detections.with_nmm/with_nms(...)`.
2. Same errors as supervision for missing confidence and for missing class ids when not class-agnostic.
3. Run `fpp.greedy_nmm` / `fpp.nms` with `semantics="supervision"` on `xyxy`, `confidence`, `class_id`.
4. NMS: `detections[keep]` (ascending input order, equal to supervision's mask selection).
5. NMM: `out = detections[r.keep]` (winners' data, tracker ids, class ids and metadata); then for groups with more than one box set `out.xyxy[t]` to the merged box and `out.confidence[t]` to the merged score, with dtypes as supervision produces them: xyxy `promote_types(input, float32)`; confidence `result_type(float32, input)` when at least one group merged, else the input dtype.

The implementer confirms each dtype rule against `Detections.with_nmm` in a test before relying on it.

## Datasets and harness

- `benchmarks/datasets/synthetic.py` gains `dense_cluster(n, ...)` whose mean degree exceeds 150 (SAHI's NMS/greedy streaming threshold), and `distinct_scores(arr, seed)` that makes scores unique within each bucket while staying in [0.05, 1) and exact in float32.
- `bench_common.py` gains reference runners: `sahi_nms`, `sahi_nmm`, `sahi_post(method, ...)`, `sv_nms_mask`, `sv_nmm_groups`, `sv_with(method, detections, ...)`, and `sahi_path(method, backend, bucket_array, thr)` that returns `"match_all"`, `"dense"`, `"csr"`, `"stream"` or `"numba_sparse"` from SAHI's own predicates (`matches_all_pairs`, `should_use_sparse`, `should_stream_survivor`, `should_stream_nmm`, `_should_use_numba_sparse`).
- Ambiguity: `ambiguous_pairs(..., semantics=)`. For supervision it flags pairs where the float32-rounded float64 metric is within 1e-6 of the threshold, or where `m32 >= f32(thr)` differs from `double(m32) > thr` only at equality (NMS strictness); equality cases are kept on purpose in boundary tests.
- `tests/python/golden/test_sahi_path_coverage.py` enumerates the golden matrix (without running comparisons) and asserts that every (method, backend, path) combination occurs.

## C++ tests and CI

- `tests/cpp/CMakeLists.txt` uses `FetchContent` for Catch2 v3 at a pinned release tag; enabled by `option(FASTPIPO_BUILD_TESTS OFF)` in the top-level CMake, never by `pip install`. Sanitizer builds use `-DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"`.
- `.github/workflows/ci.yml`:

| Job | Runner | Steps |
| --- | --- | --- |
| `test` | `ubuntu-24.04`, Python {3.10, 3.12} × NumPy {1.26.*, latest < 2.6} | install build deps, `pip install --no-build-isolation .`, `pip install -r requirements-test.txt` with the NumPy pin, `pytest tests/python -q` |
| `test-arm` | `ubuntu-24.04-arm`, Python 3.12 | same, latest NumPy |
| `cpp-sanitizers` | `ubuntu-24.04` | configure with tests and sanitizers, build, `ctest --output-on-failure` |

- `requirements-test.txt` pins `sahi==0.14.1` and `supervision==0.32.3` and adds `hypothesis`.
- `.clang-format` (Google style, 100 columns, 4-space indent) is added and applied to `include/` and `src/`; CI does not enforce it yet.

## Documentation

`README.md` (problem, install, three usage paths, semantics notes, benchmark summary with limits, status), `docs/architecture.md`, `CHANGELOG.md`. Structure steering is updated; the decision log stays in plan §16.

## Error handling

| Condition | Behavior |
| --- | --- |
| `semantics="supervision"` with `nmm` | `ValueError` naming `greedy_nmm(semantics="supervision")` |
| supervision threshold outside [0, 1] | `ValueError` (supervision's rule) |
| unknown `method` in `merge_tiles` | `ValueError` |
| masks / OBB in adapters | delegated to the reference library |
| `(N, 4, 2)` boxes in any function | `NotImplementedError` (v0.3) |
| missing confidence / class ids in `fpp.supervision` | the error supervision raises, same message intent |

## Alternatives considered

| Decision | Chosen | Alternative | Reason |
| --- | --- | --- | --- |
| Mixed-scale fix | Multi-level uniform grid | R-tree / STRtree; sort-and-sweep | Keeps the day 1 correctness argument and CSR layout; bounded memory; measured root cause is only the overflow list |
| supervision precision | float64 metric rounded to float32 | Input dtype (SAHI rule) | Exact equality with supervision; the cost is a few double operations per candidate pair |
| SAHI NMM phase 2 | Match 0.14.1 (drop chained members) | Implement PR #1524 behavior | Golden tests pin the release; the groups are still returned in `groups`, so users can merge them differently |
| NMS return type | Index array; `merge_tiles(method="nms")` returns a merge result | Always a result object | Matches `fpp.nms(...)` usage in plan §4.5 and torchvision; `merge_tiles` keeps one return type |
| supervision adapter shape | Module functions mirroring `with_nms` / `with_nmm` | Monkeypatching `Detections` methods | No global side effects; easy to call after `InferenceSlicer(overlap_filter=NONE)` |
| SAHI integration | `register()` / `unregister()` | Import-time patching | Explicit, reversible, no side effects on import |
| C++ test framework | Catch2 v3 via FetchContent | GoogleTest | Single framework, simple CMake; matches tech steering |
| Decision log | Plan §16 only | Mirror in `docs/decisions.md` | One copy to maintain |
| `out=` buffers, threads | Not in v0.1 | Add now | No measured need; merge cost is already 0.3–3 ms per image |


## Addendum (1 Dec 2026): Requirements 15–17 and review fixes

- `MergeOptions::recheck_members` (default true). `sahi_phase2` treats every member as matching when it is false. The core rejects false for anything but sahi NMM.
- `fastpipo.sahi.installed_nmm_recheck_match()` reads `NMMPostprocess._recheck_match` (added by SAHI PR #1524). `FastNMMPostprocess(recheck_match=None)` uses it; `register(nmm_recheck_match=b)` installs a subclass with a fixed default.
- `merge_tiles(semantics="supervision")` takes a separate branch: offsets in their own dtype, `result_type(boxes, offsets)` for the shift, no clamp or filter.
- NMM with threshold ≤ 0: only rank 0 of each bucket claims (SAHI `nmm_match_all`).
- Grid use for sahi depends on `T(threshold) > 0`; the IoU area filter uses the smallest of the threshold and its float/T roundings and is off below 1e-6. The grid builds one cell when extents or the median size are not finite.
- Bit-exact phase 2 (developer request, 1 Dec 2026): `Phase2Input{boxes, scores}` (float64, input order) feeds `sahi_phase2` and `nms_phase2`; `MergeResult::boxes64/scores64` carry the output. Bindings take optional `phase2_boxes`/`phase2_scores` and always return the two arrays (empty when unused). `merge_tiles(semantics="sahi")` computes `w64 = clamp(float64(boxes)) + offsets`, uses `float32(w64)` for phase 1 and returns float64; the SAHI classes build one float64 array from `bbox.box`, `score.value`, `category.id` and round it to float32 for phase 1.
