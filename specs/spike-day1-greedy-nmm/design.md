# Design: Spike day 1 — greedy NMM (sahi mode) in C++

## Overview

The day 1 deliverable is a C++17 greedy NMM for horizontal boxes that reproduces SAHI 0.14.1 `GreedyNMMPostprocess` exactly, exposed to Python through nanobind as `fpp.greedy_nmm`. A uniform grid finds candidate pairs. Golden tests compare against SAHI's numpy and numba backends on generated uniform and seam datasets.

Exactness is the main design driver. SAHI computes phase 1 in float32 (numpy, sparse, and streaming paths) or float64 (numba dense path), and phase 2 in float64. FastPiPo mirrors each formula's operation order, disables FMA contraction, and compares the threshold in the same precision SAHI does. On inputs with no ambiguous pairs, the result is then bit-identical.

## Repository layout (new files)

```text
CMakeLists.txt
pyproject.toml
include/fastpipo/
├── types.hpp                 # Metric, PairSearch, GreedyNmmOptions, GreedyNmmResult<T>
├── geometry/hbb.hpp          # HbbGeometry<T>: area, overlap test, metric, union
├── spatial/grid.hpp          # UniformGrid<T>: CSR cells + overflow list
└── algorithms/greedy_nmm.hpp # greedy_nmm<Geometry, T> declaration
src/
├── core/greedy_nmm.cpp       # implementation + explicit instantiation for float, double
└── bindings/module.cpp       # nanobind module fastpipo._core
python/fastpipo/
├── __init__.py               # __version__, greedy_nmm, sahi submodule
├── _api.py                   # validation, dtype policy, calls _core
├── _result.py                # GreedyNmmResult, Groups dataclasses
└── sahi.py                   # fpp.sahi.greedy_nmm for (N, 6) arrays
benchmarks/datasets/
├── __init__.py
└── synthetic.py              # uniform(), seam()
tests/python/
├── conftest.py               # puts repo root on sys.path for benchmarks.datasets
├── test_greedy_nmm_cases.py      # A/B/C, ties, duplicates, thresholds (no SAHI needed)
├── test_greedy_nmm_validation.py # dtype/shape/NaN/empty handling
├── property/test_pair_search.py  # grid == brute force on adversarial inputs
└── golden/
    ├── conftest.py           # importorskip("sahi"), backend fixture
    ├── sahi_reference.py     # build ObjectPrediction, run SAHI, ambiguity checks
    └── test_greedy_nmm_sahi.py
```

## C++ core

### Types (`include/fastpipo/types.hpp`)

```cpp
namespace fastpipo {
enum class Metric { IoU, IoS };
enum class PairSearch { Auto, Grid, BruteForce };  // Auto = Grid if threshold > 0 else BruteForce

struct GreedyNmmOptions {
    Metric metric = Metric::IoS;
    double threshold = 0.5;
    bool class_agnostic = false;
    PairSearch pair_search = PairSearch::Auto;
};

template <typename T>
struct GreedyNmmResult {
    std::vector<T> boxes;           // K * 4, merged boxes in output order
    std::vector<T> scores;          // K
    std::vector<std::int64_t> class_ids;  // K
    std::vector<std::int64_t> keep;       // K, input index of each keeper
    std::vector<std::int64_t> indptr;     // K + 1
    std::vector<std::int64_t> indices;    // phase 1 members, rank order within each keeper
    std::vector<std::uint8_t> merged;     // same length as indices
};
}
```

### Geometry policy (`geometry/hbb.hpp`)

`HbbGeometry<T>` wraps a pointer to `N × 4` boxes and provides:

| Function | Precision | Formula (operation order is part of the contract) |
| --- | --- | --- |
| `area(i)` | T | `max(T(0), x2 - x1) * max(T(0), y2 - y1)` |
| `overlaps(i, j)` | T | `min(x2i, x2j) > max(x1i, x1j) && min(y2i, y2j) > max(y1i, y1j)` |
| `metric(i, j, m)` | T | `inter = max(0, min(x2) - max(x1)) * max(0, min(y2) - max(y1))`; IoU `inter / ((area_i + area_j) - inter)`; IoS `inter / min(area_i, area_j)`; 0 if the denominator is ≤ 0 |
| `metric64(box_a, box_b, m)` | double | Same formulas on `std::array<double, 4>`, used by phase 2. Returns "no match" when the denominator is ≤ 0 |
| `unite(a, b)` | double | `(min x1, min y1, max x2, max y2)` |

The algorithm is written against this policy interface. OBB later adds `ObbGeometry<T>` with the same members, so `greedy_nmm` does not change.

Why this order matches SAHI: numpy evaluates `np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)` and `areas[:, None] + areas[None, :] - inter`, which is `(a_i + a_j) - inter`. Addition and multiplication of two operands are commutative in IEEE 754, so argument order inside a pair does not matter, but grouping does.

### Threshold precision

NumPy 2 (NEP 50) compares a float32 array against a Python float in float32 (verified on NumPy 2.5.4: `float32(0.7) >= 0.7` is True, while the float64 comparison is False). Phase 1 therefore compares `metric_T >= static_cast<T>(threshold)`. The numba dense path compares float64 against float64, which a float64 input reproduces. Phase 2 compares float64 against the float64 threshold.

### Algorithm (`algorithms/greedy_nmm.hpp`, `src/core/greedy_nmm.cpp`)

```text
greedy_nmm<Geom, T>(boxes, scores, class_ids?, n, opts) -> GreedyNmmResult<T>

1. Buckets: if class_agnostic or class_ids == null -> one bucket of all indices
   else stable-group indices by class id, buckets in ascending class id.
2. For each bucket:
   a. Rank: sort bucket indices with key (score desc, x1, y1, x2, y2 asc, index asc).
      Renumber as rank positions 0..m-1 so "later in rank" is an integer compare
      and sorting members is an integer sort.
   b. Phase 1:
      suppressed[m] = false
      search = Grid if pair_search == Grid or (Auto and threshold > 0) else BruteForce
      for p in 0..m-1:
          if suppressed[p]: continue
          members = candidates(p) filtered by: q > p, !suppressed[q],
                    metric(p, q) >= T(threshold)
          sort members ascending (rank order); suppressed[members] = true
          record keeper p with members
      BruteForce candidates(p) = p+1..m-1.
      Grid candidates(p) = grid query (below).
   c. Phase 2, per keeper in rank order:
      B = box_p as double[4]; s = score_p; c = class_p
      for q in members:
          if metric64(B, box_q) >= threshold:
              c = (s > score_q) ? c : class_q
              B = unite(B, box_q); s = max(s, score_q); merged = 1
          else merged = 0
      append (T(B), s, c), keep = original index of p, CSR members (original indices)
3. Concatenate buckets in order.
```

For `threshold <= 0`, the brute-force loop already gives SAHI's match-all result, because every metric is ≥ 0. The first keeper absorbs the rest of its bucket in rank order. No special path is needed.

Scores stay in T throughout. `max` of two T values returns one of them exactly, so output scores are bit-identical to an input score. The class tie rule (`s > score_q`, otherwise take j's class) matches `get_merged_category`.

### Uniform grid (`spatial/grid.hpp`)

Built per bucket over rank positions, only when `threshold > 0`.

- **Eligible boxes:** boxes with positive width and height. Zero-area and inverted boxes have metric 0 with everything, so they can never match when `threshold > 0`. They are kept out of the grid, never returned as candidates, and become keepers with no members when their turn comes.
- **Cell size:** `s = max(median width, median height)` of eligible boxes, as double. Then grow `s` until `cols * rows <= max(1, 4 * m)`. Origin is the bucket's `(min x1, min y1)`.
- **Cell index:** `floor((x - origin_x) / s)` clamped to `[0, cols - 1]`, computed in double. Subtraction and division by a positive constant are monotonic in IEEE 754, so if two boxes share an interior point, the cell containing that point lies inside both boxes' cell ranges. This makes the grid return a superset of all positive-overlap pairs.
- **Insertion:** a box covering at most 16 cells is inserted into each. Larger boxes go to an overflow list. Storage is CSR built with a counting pass, a prefix sum, and a fill pass, giving O(m + cells) memory.
- **Query for p:** if p is an overflow box, scan all positions `q > p`. Otherwise visit p's cells and the overflow list. A `stamp[q] == p` array ensures each candidate is evaluated once. Each candidate passes `overlaps(p, q)` before `metric(p, q)`.

The grid only skips pairs that cannot reach a positive threshold, so its result always equals brute force.

### Numerical build flags

`CMakeLists.txt` sets `-ffp-contract=off` (GCC/Clang) or `/fp:precise` (MSVC) on the core target and never enables fast-math. x86-64 SSE2 and aarch64 have no excess precision, so `float` math is evaluated in float32.

## Bindings (`src/bindings/module.cpp`)

- Module `fastpipo._core`, built with `nanobind_add_module(_core STABLE_ABI NB_STATIC ...)`, linking `fastpipo::fastpipo`.
- One function per dtype, `greedy_nmm_f32` and `greedy_nmm_f64`. Both take:
  - `boxes: nb::ndarray<const T, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>`
  - `scores: nb::ndarray<const T, nb::shape<-1>, nb::c_contig, nb::device::cpu>`
  - `class_ids: std::optional<nb::ndarray<const int64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>`
  - `metric: int`, `threshold: double`, `class_agnostic: bool`, `pair_search: int`
- The computation runs inside `nb::gil_scoped_release`. Each result vector is moved to the heap and returned as an `nb::ndarray<nb::numpy, ...>` owned by an `nb::capsule`, so there is no copy on return.
- The function returns a tuple `(boxes, scores, class_ids, keep, indptr, indices, merged)`.

## Python layer

### `_api.py`

`greedy_nmm(boxes, scores, class_ids=None, *, threshold=0.5, metric="ios", class_agnostic=False, semantics="sahi")` validates and then calls `_greedy_nmm_impl(..., pair_search="auto")`. Tests call `_greedy_nmm_impl` directly to force `"grid"` or `"brute_force"`.

Validation order:

1. Check `semantics`, then `metric`, then that `threshold` is not NaN.
2. `boxes = np.asarray(boxes)`. Shape `(N, 4, 2)` raises `NotImplementedError` (OBB, v0.3). Any other shape except `(N, 4)` raises `ValueError`.
3. dtype policy: float32/float64 are kept and any other dtype is converted to float32; non-contiguous arrays are made contiguous. Each copy logs at debug level on `logging.getLogger("fastpipo")`.
4. `scores` gets shape `(N,)` and is converted to the boxes dtype. `class_ids` gets shape `(N,)`; int32/int64 are cast to int64, and floats are accepted only if `np.all(c == np.round(c))`.
5. NaN/inf in boxes or scores raises `ValueError`.
6. N == 0 returns an empty result without calling C++.

### `_result.py`

```python
@dataclass(frozen=True)
class Groups:
    indptr: np.ndarray   # (K + 1,) int64
    indices: np.ndarray  # (M,) int64, phase 1 members in rank order
    merged: np.ndarray   # (M,) bool

@dataclass(frozen=True)
class GreedyNmmResult:
    boxes: np.ndarray; scores: np.ndarray; class_ids: np.ndarray
    keep: np.ndarray; groups: Groups
```

### `sahi.py`

`fpp.sahi.greedy_nmm(predictions, *, threshold=0.5, metric="ios", class_agnostic=False)` splits an `(N, 6)` array into boxes, scores, and class ids, then calls `greedy_nmm`. It does not import the `sahi` package.

## Build configuration

- `pyproject.toml`:
  - build backend `scikit_build_core.build`; build requires `scikit-build-core>=1.1`, `nanobind>=3.1`;
  - project `fastpipo` 0.0.1.dev0, `requires-python = ">=3.10"`, dependency `numpy>=1.26`;
  - optional `test = ["pytest", "sahi==0.14.1", "numba", "shapely"]`;
  - `[tool.scikit-build]`: `wheel.packages = ["python/fastpipo"]`, `cmake.version = ">=3.20"`, `build-dir = "build/{wheel_tag}"`, `wheel.py-api = "cp312"`.
- `CMakeLists.txt`: `cmake_minimum_required(VERSION 3.20)`, C++17 required with no extensions, a `fastpipo` STATIC library with `POSITION_INDEPENDENT_CODE ON` and alias `fastpipo::fastpipo`, the FP flags above, `-Wall -Wextra` on GCC/Clang, and `find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)`, adding `Development.SABIModule` only when `CMAKE_VERSION` is at least 3.26, since that component first appeared there. nanobind is found via `python -m nanobind --cmake_dir`.
- Developer install in the existing env: `pip install scikit-build-core nanobind ninja cmake` then `pip install --no-build-isolation -ve .`.

## Test datasets (`benchmarks/datasets/synthetic.py`)

Both generators return `(N, 6)` float32 `[x1, y1, x2, y2, score, class_id]` and are deterministic for a given seed (`np.random.default_rng(seed)`).

- **`uniform(n, num_classes=3, image_wh=(4000, 3000), seed=0)`**: object centers uniform over the image, widths and heights log-normal around 1.5% of the shorter side, 1–3 jittered duplicates per object (offset ≤ 10% of size, score jitter ±0.05), class per object.
- **`seam(n, num_classes=3, image_wh=(4000, 3000), tile=512, overlap=0.2, seed=0)`**: tiles laid out as SAHI does. Each object produces one box per tile it intersects, clipped to that tile, with small jitter and per-tile score jitter. Objects crossing seams yield 2–4 partial boxes.
- **Common post-processing:** clip to the image, quantize coordinates to multiples of 1/64 px (exact in float32 below 2^18 px), enforce `x2 ≥ x1`, `y2 ≥ y1`, cast scores to float32 in [0.05, 1), and truncate to exactly n rows.

## Golden test harness (`tests/python/golden/sahi_reference.py`)

1. **SAHI run.** Convert the float32 array to `ObjectPrediction(bbox=[float]*4, score=float, category_id=int, category_name=str(id), shift_amount=[0, 0], full_shape=None)`. Under the selected backend (fixture sets `set_postprocess_backend`, then restores `"auto"`), run:
   - `batched_greedy_nmm(arr, ...)` (or `greedy_nmm` when class-agnostic) for keepers and members;
   - `GreedyNMMPostprocess(...)(predictions)` for merged outputs, read back as `bbox.to_xyxy()`, `score.value`, `category.id`.
2. **Phase 1 ambiguity.** Use shapely `STRtree` (a SAHI dependency) to get intersecting pairs within each bucket. Compute the metric in float32 (SAHI numpy order) and float64. A pair is ambiguous if `|m64 − thr| < 1e-6`, or if `(m32 >= f32(thr)) != (m64 >= thr)`.
3. **Dataset filter.** `drop_ambiguous(arr, metric, thr, agnostic)` removes the lower-ranked box of each ambiguous pair and repeats until none remain (at most 5 rounds, then the test fails as a harness error).
4. **Phase 2 ambiguity.** Replay phase 2 from SAHI's groups in float64 and flag checks with `|m − thr| < 1e-6`. These are reported in the test output and excluded from the box/score/class comparison of the affected keeper only.
5. **Comparison** follows Requirement 7.4. Keepers, order, and members are exact. Classes are exact. Scores are bit-exact (`np.array_equal` on float32). Boxes are compared with `np.allclose(rtol=1e-5, atol=1e-3)`, and bit-exactness is recorded with a `record_property`.

Test matrix: `{uniform, seam} × {iou, ios} × {class-aware, class-agnostic} × {0.5, 0.3} × {small, large} × {numpy, numba}`.

- small = 1,500 boxes (500 per class when class-aware);
- large = 7,500 boxes with 3 classes (2,500 per class), or 2,500 boxes when class-agnostic. This keeps every bucket ≥ 2,000 so SAHI takes its sparse or streaming path.

## Error handling

| Condition | Behavior |
| --- | --- |
| Unknown `metric` / `semantics` | `ValueError` |
| `semantics="supervision"` | `NotImplementedError` (v0.1) |
| `(N, 4, 2)` boxes | `NotImplementedError` (v0.3) |
| Wrong shape or length mismatch | `ValueError` naming the argument and shapes |
| NaN/inf in boxes or scores, NaN threshold | `ValueError` |
| Non-integer float class ids | `ValueError` |
| C++ `std::bad_alloc` | nanobind translates to `MemoryError` |

## Alternatives considered

| Decision | Chosen | Alternative | Reason |
| --- | --- | --- | --- |
| Broad phase | Uniform grid with overflow list | R-tree / STRtree | Simple, cache-friendly, fast for the uniform and seam sets on day 1. Mixed-scale is handled by the overflow list. Revisit after day 2 benchmarks on clustered and mixed-scale sets |
| Phase 2 precision | float64 always | Input dtype | SAHI's phase 2 is float64. Matching it is required for exact boxes |
| Threshold ≤ 0 | Replicate SAHI (match-all via brute force) | Reject | Falls out of the general loop at no cost |
| Output order | Same as SAHI | Unspecified | Free to match, and it makes golden tests direct |
| C++ tests | Deferred to v0.1 | Catch2 now | Python golden and brute-force tests cover correctness for the spike at lower cost |
| Library type | STATIC core + module | Header-only | Explicit instantiation keeps compile times and the binding module small |
