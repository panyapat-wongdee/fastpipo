# Implementation plan: v0.8 — classification, semantic and instance mask post-processing

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fpp.classify`, `fpp.semantic_masks`, the instance decoders (`masks_from_prototypes`, `paste_masks`,
`resize_masks`), `fpp.CropMasks`, and `masks=` on `nms` / `greedy_nmm` / `soft_nms` / `merge_tiles` with supervision
0.32.3 semantics, plus the supervision and SAHI adapters on masks; version 0.8.0, not released.

**Architecture:**
- Python validates, resolves geometry from the v0.7 `ImageMeta`, and does every computation whose bits must follow a
  NumPy reference call (softmax, `np.dot` merged scores, `exp` of soft-NMS, BLAS matmul of prototype logits).
- C++ (`include/fastpipo/masks/`, `src/core/masks.cpp` at `-O3`) does the pixel work: one bilinear kernel defined as
  torch's float32 CPU formula, the decode pipelines built on it (threshold to bool, argmax, box-limited output), and
  crop-based mask overlap, NMS, transitive NMM with union crops, shift-and-clip.
- Internally every mask set is a `CropMasks`; dense input is converted on entry and converted back on output, so the
  output has the input's form.

**Tech Stack:** C++17, nanobind, Catch2, Python 3.10+, NumPy 1.26/2.x, pytest, hypothesis. References (tests skip
when absent; CI does not install the starred ones): supervision 0.32.3, SAHI 0.14.1, torch*, torchvision 0.26.0*,
ultralytics 8.4.222* (run only, never imported by the package, never copied), transformers* (Apache-2.0).

**Spec:** `.kiro/specs/v0.8-masks-classification/design.md` (approved 6 Dec 2026). Read it before every task. Where a
real reference run disagrees with the spec's description of that reference, the run wins: fix the spec in the same
commit and say so in the commit message.

## Global Constraints

- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`. NumPy 1.26 check:
  `/tmp/np126/bin/python -m pip install --no-build-isolation .`, then run the task's new test files with it.
- Rebuild after C++ changes: `python -m pip install -e . --no-build-isolation -q`.
- C++ tests: `cmake --build build/cpp -j && ctest --test-dir build/cpp --output-on-failure`; sanitizers:
  `cmake --build build/asan -j && ./build/asan/tests/cpp/fastpipo_tests`.
- Full Python suite (~15 min, run in the background and poll): `python -m pytest -q -p no:cacheprovider tests/python`.
  Run it after Task 7, Task 9 and Task 10 only.
- Commits: `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. English only.
  Never push, never tag. Never add `secret/`, weights, datasets or home paths.
- No Python or nanobind headers in `include/` or `src/core/`; no OpenCV or torch in C++; no NumPy C API. Runtime
  dependency stays `numpy>=1.26`; supervision and SAHI are imported lazily inside the adapters only.
- The library is built with `-ffp-contract=off` (PUBLIC, `CMakeLists.txt`). The bilinear kernel gets its FMAs from
  `std::fma` (or an explicit FMA intrinsic on a path dispatched only when the CPU has FMA), never from contraction.
  Every build path (scalar, SIMD, x86, aarch64, `-DFASTPIPO_NO_DISPATCH`) gives the same bits.
- New C++ definitions live in `src/core/masks.cpp` (added to `add_library(fastpipo ...)`), declared `extern template`
  or plain functions in the headers, so nanobind's `-Os` does not compile the hot loops (v0.7 finding).
- No default activation, threshold or chain; every mask threshold is a required keyword. Dense masks must be `bool`.
- Tie rule for every mask function: score descending, then the box `x1, y1, x2, y2` ascending, then input index.
- Logging: `logging.getLogger("fastpipo")`, debug level, for dtype conversions and copies.

## Review Focus

- **Mask pixels outside their box.** supervision computes overlap on the whole mask; a mask that spills past its
  detection box must still suppress and merge exactly as supervision does. Candidate pairs come from the tight pixel
  bounds of the masks, never from `boxes`. Test in Task 7.
- **Empty masks.** Area 0 (dense all-False, or a `CropMasks` crop with `h == 0` or `w == 0`) gives overlap 0 with
  everything, is never suppressed by overlap, merges with nothing, and round-trips through `to_dense`. Test in Task 2
  and Task 7.
- **Large images.** `H * W > 2**24` (e.g. 4100×4100) switches supervision's pixel counts to float64; FastPiPo must
  switch at the same bound, including exactly `2**24`. Test in Task 7.
- **Boxes partly or fully outside the image in decoders.** `paste_masks` with negative or beyond-image boxes gives the
  clipped paste (empty when fully outside, where torchvision raises); `masks_from_prototypes` with a box past the
  image keeps only in-image pixels; `output="crop"` stays inside the image. Test in Task 5 and Task 6.
- **Tile masks crossing the image border.** In `merge_tiles`, a tile mask whose shifted crop extends past
  `image_shape` is clipped as `move_masks` / `CompactMask.with_offset` do, and a crop fully outside becomes empty.
  Test in Task 8.

---

### Task 1: Classification

**Files:**
- Create: `python/fastpipo/_classify.py`, `tests/python/test_classify.py`
- Modify: `python/fastpipo/_result.py` (`ClassifyResult`, `MultiLabel`), `python/fastpipo/__init__.py` (export
  `classify`, `ClassifyResult`, `MultiLabel`)
- Test: `tests/python/golden/test_classify_golden.py` (torch; skips without it)

**Interfaces:**
- Produces:
  ```python
  def classify(logits, *, activation: str, top_k: int = 5) -> ClassifyResult
  @dataclass(frozen=True)
  class ClassifyResult:
      probs: np.ndarray    # input shape, input dtype (float32/float64)
      indices: np.ndarray  # (k,) or (B, k) int64
      scores: np.ndarray   # (k,) or (B, k)
      def above(self, threshold: float) -> MultiLabel
  @dataclass(frozen=True)
  class MultiLabel:
      indptr: np.ndarray   # (B + 1,) int64; B = 1 for 1-D input
      indices: np.ndarray  # (M,) int64, per row by score descending, ties ascending class index
      scores: np.ndarray   # (M,)
  ```

- [ ] **Step 1: Write the failing tests** in `tests/python/test_classify.py`:
  - `test_softmax_rows_sum_to_one`: `classify(np.array([[1., 2., 3.], [0., 0., 0.]], np.float32), activation="softmax", top_k=3)`;
    `probs.sum(1)` within `1e-6` of 1; `indices[0] == [2, 1, 0]`; `indices[1] == [0, 1, 2]` (ties ascending).
  - `test_sigmoid_and_none`: sigmoid of `[0.]` is `0.5`; `activation="none"` returns the input values unchanged.
  - `test_top_k_clamps_to_k`: `top_k=10` on `K=3` gives 3 columns.
  - `test_one_dimensional_input`: `(K,)` gives `indices.shape == (k,)` and `above(...).indptr.shape == (2,)`.
  - `test_above_is_inclusive`: probs `[0.5, 0.2, 0.5]`, `above(0.5)` gives indices `[0, 2]`.
  - `test_validation`: missing `activation` → `TypeError`; unknown activation, NaN/inf logits, `K == 0`, `top_k < 1`,
    3-D input, non-finite threshold → `ValueError`; int logits are converted to float32 (debug log).
- [ ] **Step 2: Run** `python -m pytest -q tests/python/test_classify.py`. Expected: FAIL (`AttributeError: classify`).
- [ ] **Step 3: Implement** in `_classify.py`: softmax `e = np.exp(x - x.max(-1, keepdims=True)); e / e.sum(-1, keepdims=True)`
  in the input dtype; sigmoid `1 / (1 + np.exp(-x))`; ranking `np.argsort(-p, axis=-1, kind="stable")` then `[..., :k]`.
- [ ] **Step 4: Write the golden test** `test_classify_golden.py`: random logits `(8, 1000)` with distinct values,
  float32: probs equal `torch.softmax` / `torch.sigmoid` within `1e-6` relative; indices equal `torch.topk(..., 5).indices`.
- [ ] **Step 5: Run** both files. Expected: PASS.
- [ ] **Step 6: Commit** `feat: fpp.classify (softmax, sigmoid, top-k, multi-label)`.

### Task 2: CropMasks and the CompactMask bridge

**Files:**
- Create: `include/fastpipo/masks/crops.hpp`, `src/core/masks.cpp`, `tests/cpp/test_masks.cpp`,
  `python/fastpipo/_masks.py`, `tests/python/test_crop_masks.py`
- Modify: `CMakeLists.txt` (`src/core/masks.cpp`), `tests/cpp/CMakeLists.txt` (`test_masks.cpp`),
  `src/bindings/module.cpp`, `python/fastpipo/__init__.py` (export `CropMasks`), `python/fastpipo/supervision.py`
- Test: `tests/python/golden/test_compact_mask_bridge.py`

**Interfaces:**
- Produces (C++, `namespace fastpipo::masks`):
  ```cpp
  struct CropSet {  // non-owning view
      const std::uint8_t* data; const std::int64_t* indptr;
      const std::int32_t* offsets;  // n * 2: x, y
      const std::int32_t* shapes;   // n * 2: h, w
      std::size_t n; std::int32_t image_h, image_w;
  };
  struct OwnedCrops { std::vector<std::uint8_t> data; std::vector<std::int64_t> indptr;
                      std::vector<std::int32_t> offsets, shapes; CropSet view(std::int32_t h, std::int32_t w) const; };
  OwnedCrops dense_to_crops(const std::uint8_t* dense, std::size_t n, std::int32_t h, std::int32_t w);  // tight bounds
  void crops_to_dense(const CropSet& c, std::uint8_t* out);  // out: n*h*w, written fully
  std::int64_t crop_area(const CropSet& c, std::size_t i);
  ```
- Produces (bindings): `_core.dense_to_crops(dense) -> (data, indptr, offsets, shapes)`,
  `_core.crops_to_dense(data, indptr, offsets, shapes, h, w) -> (N, H, W) bool`; GIL released.
- Produces (Python):
  ```python
  @dataclass(frozen=True)
  class CropMasks:
      data: np.ndarray; indptr: np.ndarray; offsets: np.ndarray; shapes: np.ndarray; image_shape: tuple[int, int]
      @classmethod
      def from_dense(cls, masks) -> "CropMasks"
      def to_dense(self) -> np.ndarray
      def crop(self, i: int) -> np.ndarray      # (h, w) bool view
      def select(self, indices) -> "CropMasks"
      def area(self) -> np.ndarray              # (N,) int64
      def tight_boxes(self) -> np.ndarray       # (N, 4) float64 xyxy, exclusive max: x, y, x + w, y + h
      def __len__(self) -> int
  def _as_crops(masks, n: int, name="masks") -> tuple[CropMasks, bool]  # (crops, was_dense); validation below
  def _like_input(crops: CropMasks, was_dense: bool)                    # dense or CropMasks back
  ```
  `fastpipo.supervision.from_compact_mask(cm) -> CropMasks`, `to_compact_mask(crops) -> sv.CompactMask`.

- [ ] **Step 1: Write the failing C++ test** `test_masks.cpp`: `dense_to_crops` on 3 masks of 5×7 (one empty, one
  single pixel at (6, 4), one L shape) gives the tight offsets/shapes (`{0,0}/{0,0}` for empty) and
  `crops_to_dense` restores the input exactly.
- [ ] **Step 2: Run** ctest. Expected: FAIL (build error, missing header).
- [ ] **Step 3: Implement** `crops.hpp` / `masks.cpp` and the two bindings.
- [ ] **Step 4: Write the failing Python tests** `test_crop_masks.py`:
  - `test_dense_round_trip` (hypothesis, random bool `(N, H, W)` with N ≤ 6, H, W ≤ 40): `from_dense(m).to_dense() == m`.
  - `test_empty_mask_has_zero_shape`, `test_area_matches_sum`, `test_select_and_crop_view`.
  - `test_constructor_validates`: crop outside the image, `indptr` not matching `h * w`, negative shapes, wrong dtypes
    → `ValueError`.
  - `test_as_crops_rejects_non_bool`: uint8 dense masks → `ValueError` mentioning `.astype(bool)`; wrong `N` or ndim →
    `ValueError`; `CropMasks` passes through with `was_dense=False`.
- [ ] **Step 5: Implement** `_masks.py`; run. Expected: PASS.
- [ ] **Step 6: Write the golden test** `test_compact_mask_bridge.py`: for `sv.CompactMask.from_dense(m, xyxy, (H, W))`
  with boxes that are tight, loose and cutting the mask: `from_compact_mask(cm).to_dense() == cm.to_dense()`, offsets
  and crop shapes equal `cm.offsets` / crop shapes; `to_compact_mask(from_compact_mask(cm))` has identical crops,
  offsets and `to_dense()`.
- [ ] **Step 7: Implement** the two adapter functions (decode with supervision's own crop accessor, encode with
  `CompactMask(rles, crop_shapes, offsets, image_shape)` and `_mask_to_rle_counts`; supervision imported lazily).
  Run. Expected: PASS.
- [ ] **Step 8: Commit** `feat: fpp.CropMasks and the supervision CompactMask bridge`.

### Task 3: Bilinear kernel and its NumPy reference

**Files:**
- Create: `include/fastpipo/masks/bilinear.hpp`, `tests/python/bilinear_reference.py` (test-only),
  `tests/python/test_bilinear_kernel.py`
- Modify: `src/core/masks.cpp`, `tests/cpp/test_masks.cpp`, `src/bindings/module.cpp`
- Test: `tests/python/golden/test_bilinear_golden.py` (torch; skips without it)

**Interfaces:**
- Produces (C++):
  ```cpp
  struct Axis { std::vector<std::int32_t> i0, i1; std::vector<float> l0, l1; };  // per output index
  Axis bilinear_axis(std::int32_t in, std::int32_t out);  // spec formula: s = f32(in)/f32(out), src = max(fma(s, j+0.5, -0.5), 0)
  // value at (r, c) = fma(h0, fma(w0, a, w1*b), h1 * fma(w0, c_, w1*d)) using src rows y.i0/y.i1, cols x.i0/x.i1
  void bilinear(const float* src, std::int32_t in_h, std::int32_t in_w, std::ptrdiff_t row_stride,
                const Axis& y, const Axis& x, std::int32_t r0, std::int32_t r1, std::int32_t c0, std::int32_t c1,
                float* out, std::ptrdiff_t out_row_stride);  // writes output rows [r0, r1) x cols [c0, c1)
  ```
- Produces (binding, used by tests and later tasks): `_core.bilinear_f32(src (N, h, w) float32, out_h, out_w)
  -> (N, out_h, out_w) float32`.
- Produces (test-only): `bilinear_reference.resize(src: np.ndarray, out_h: int, out_w: int) -> np.ndarray`, the spec
  formula in NumPy with a correctly rounded float32 FMA (`fma32(a, b, c)`).

- [ ] **Step 1: Write `bilinear_reference.py`** with `fma32` and a self-test in `test_bilinear_kernel.py`:
  `test_fma32_is_correctly_rounded` compares `fma32` with exact `fractions.Fraction` arithmetic rounded to float32
  (round half even) on 20,000 random triples plus constructed halfway cases (a product whose exact sum lies halfway
  between two float32 values, positive and negative, and cases where a plain float64 sum double-rounds). Expected:
  0 differences. Run it; fix `fma32` until it passes (this is the gate for using it as a reference).
- [ ] **Step 2: Write the failing kernel tests** in `test_bilinear_kernel.py`:
  `test_kernel_equals_reference` over sizes (1→1, 1→5, 5→1, 28→137, 30→211×77, 160→640, 160→427×640, 137→28,
  640×480→333×250, 3→2, 2→3, equal size) and random float32 maps: `_core.bilinear_f32` equals `resize` bit for bit
  (`np.array_equal` on `.view(np.uint32)`); `test_no_dispatch_path_same_bits` toggles the SIMD path off (a
  `_core._masks_set_simd(bool)` hook like `_pack_set_simd`, if a SIMD path exists) and compares.
- [ ] **Step 3: Write the C++ test**: `bilinear_axis(2, 4)` gives `i0 = {0,0,0,1}`, `i1 = {1,1,1,1}`, and a 2×2 →
  4×4 resize of `{0, 1, 2, 3}` equals hand-computed values `{0, 0.25, 0.75, 1, ...}` (first row).
- [ ] **Step 4: Run** both. Expected: FAIL (missing binding / header).
- [ ] **Step 5: Implement** `bilinear.hpp`, definitions in `masks.cpp`, binding. Speed-up approach is the builder's
  (separable rows, SIMD with FMA dispatch); bits must not change.
- [ ] **Step 6: Run** the kernel tests, ctest, ASan, and the same test file under `/tmp/np126`. Expected: PASS.
- [ ] **Step 7: Write the golden test** `test_bilinear_golden.py`: torch `F.interpolate(x[None], (oh, ow),
  mode="bilinear", align_corners=False)` on the size list of Step 2 equals `_core.bilinear_f32` bit for bit for every
  upscale and for 640×480→333×250; for strong shrinks (137→28, 30→w < 30) record the count of 1-ulp differences and
  assert it is ≤ 1 ulp everywhere (the spec's known torch shrink path). Run. Expected: PASS.
- [ ] **Step 8: Build with `-DFASTPIPO_NO_DISPATCH`** (command in the v0.7 notes:
  `cmake -S . -B /tmp/nodisp -DFASTPIPO_BUILD_TESTS=ON -DFASTPIPO_BUILD_PYTHON=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-DFASTPIPO_NO_DISPATCH"`),
  run its ctest. Expected: PASS.
- [ ] **Step 9: Commit** `feat: torch-exact float32 bilinear kernel for mask decoding`.

### Task 4: semantic_masks and resize_masks

**Files:**
- Create: `python/fastpipo/_decode.py`, `include/fastpipo/masks/decode.hpp`, `tests/python/test_decode_maps.py`
- Modify: `src/core/masks.cpp`, `src/bindings/module.cpp`, `python/fastpipo/__init__.py` (export `semantic_masks`,
  `resize_masks`), `requirements-bench.txt` (add `transformers`, pinned to the installed version)
- Test: `tests/python/golden/test_decode_maps_golden.py` (torch / transformers; skips without them)

**Interfaces:**
- Consumes: Task 3 `Axis`, `bilinear`; Task 2 `OwnedCrops`, `_like_input`; v0.7 `ImageMeta` (`orig_shape`,
  `resized_shape`, `crop`, `pad`, `output_shape`) and `BatchMeta`.
- Produces (Python):
  ```python
  def semantic_masks(logits, meta, *, threshold=None, chain="two_step")  # ndarray or list of ndarrays
  def resize_masks(masks, meta, *, threshold, chain="two_step", output="dense")  # (N, H, W) bool or CropMasks
  def _image_meta(meta) -> ImageMeta          # one-image BatchMeta or ImageMeta; ResizeCrop (crop != (0, 0)) -> ValueError
  def _valid_region(meta: ImageMeta) -> tuple[int, int, int, int]  # (top, left, h, w) in model-input pixels
  ```
- Produces (C++): `decode_maps(...)` running `[optional upsample to mid size] -> cut -> resize to (H, W)` per map with
  a mode: threshold `> t` to bool (dense or box-limited crops) or argmax over maps to int32. Exact signature is the
  builder's; Task 5 reuses it with a box per map.

- [ ] **Step 1: Investigate `"direct"`.** `pip install transformers` into the env (record the version in
  `requirements-bench.txt`). Read `post_process_semantic_segmentation` (SegFormer) and Mask2Former's
  `post_process_instance_segmentation` / `post_process_semantic_segmentation`: write down in the spec's
  "Semantic segmentation" section the exact resize calls, whether padding is removed and how. If there is no padding
  rule, `"direct"` with any non-zero `meta.pad` raises `ValueError`. Commit the spec fix with this task.
- [ ] **Step 2: Write the failing tests** in `test_decode_maps.py`, each comparing with a NumPy pipeline built from
  `bilinear_reference.resize` (bit-exact):
  - `test_semantic_two_step_letterbox`: `Letterbox(640, square=False)` meta of a 480×640 image, logits `(5, 120, 160)`
    → labels `(480, 640)` int32 equal the reference (upsample to `output_shape`, cut `_valid_region`, resize, argmax
    first maximum).
  - `test_semantic_batch_returns_list`: `(2, C, h, w)` with a two-image `BatchMeta` of different sizes.
  - `test_semantic_single_channel_threshold`: `C == 1` without threshold → `ValueError`; with `threshold=0` → bool.
  - `test_threshold_with_many_classes_raises`, `test_resize_crop_meta_raises`, `test_meta_length_mismatch_raises`,
    `test_resize_masks_requires_threshold` (`TypeError`), `test_unknown_chain_raises`.
  - `test_resize_masks_dense_and_crop_agree`: `output="crop"` equals `CropMasks.from_dense(output="dense")` (offsets,
    shapes, data) on random maps; `N == 0` gives `(0, H, W)` / empty `CropMasks`.
  - `test_direct_chain` per the rule recorded in Step 1.
  - `test_no_full_size_float_intermediate` (Linux only): a `(150, 128, 128)` → 4000×3000 semantic call raises the
    process's max RSS (`resource.getrusage`) by less than 2 GB (a full float32 intermediate would be 7.2 GB).
- [ ] **Step 3: Run.** Expected: FAIL (`AttributeError`).
- [ ] **Step 4: Implement** `decode.hpp` (+ `masks.cpp`, bindings) and `_decode.py`. float64 logits are converted to
  float32 (debug log); NaN/inf → `ValueError`.
- [ ] **Step 5: Run** the tests. Expected: PASS.
- [ ] **Step 6: Write the golden tests** `test_decode_maps_golden.py`: torch `F.interpolate` chain (two-step) on the
  same cases; transformers' own post-processing for `"direct"` (SegFormer semantic, Mask2Former instance maps through
  its resize step only). Pixel criterion of the spec: labels / masks equal except pixels whose reference value is
  within `1e-5` of the threshold (or top-two classes within `1e-5`), counted and printed as ambiguous. Run. Expected:
  PASS.
- [ ] **Step 7: Commit** `feat: fpp.semantic_masks and fpp.resize_masks (two-step and direct chains)`.

### Task 5: masks_from_prototypes (YOLO-seg)

**Files:**
- Modify: `python/fastpipo/_decode.py`, `src/core/masks.cpp`, `src/bindings/module.cpp` (if a new entry is needed),
  `python/fastpipo/__init__.py`
- Test: `tests/python/test_decode_prototypes.py`, `tests/python/golden/test_decode_prototypes_golden.py`
  (ultralytics + torch; skips without them)

**Interfaces:**
- Consumes: Task 4 `decode_maps` (box-limited threshold mode), `_image_meta`, `_valid_region`.
- Produces: `masks_from_prototypes(protos, coefficients, boxes, meta, *, output="dense")`.

- [ ] **Step 1: Write the failing tests** in `test_decode_prototypes.py` against a NumPy pipeline (`coefficients @
  protos` with NumPy, `bilinear_reference.resize`, threshold `> 0`, box rule `x1 <= c < x2`, `y1 <= r < y2`):
  - `test_matches_reference_letterbox_centered`, `test_matches_reference_not_centered`,
    `test_matches_reference_stretch_resize` (`fpp.Resize`, no pad, `f == 1`).
  - `test_upsample_factor`: total pads giving `f = 1, 2, 4` for `s = 4` (e.g. pads 0, 2, 1 pixel at 4× resolution);
    `s = 8` protos use `f = 8 // gcd(...)`.
  - `test_box_outside_image`: box `[-50, -50, 10, 10]` and `[W - 5, H - 5, W + 40, H + 40]` keep only in-image pixels;
    a box fully outside gives an empty mask (Review Focus).
  - `test_crop_equals_dense`, `test_empty_n`.
  - Validation: non-integer or unequal stride → `ValueError`; `coefficients.shape[1] != protos.shape[0]`, boxes shape,
    NaN → `ValueError`; float16 protos converted (debug log); `ResizeCrop` meta → `ValueError`; a pad cut not whole
    at resolution `f` → `ValueError`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** in `_decode.py` (logits by NumPy matmul in float32; `f` and the cut from `meta`; the
  box-limited path of `decode_maps`).
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Write the golden test**: Ultralytics `ops.process_mask_native(protos, coef, boxes, shape)` on random
  protos for the five size pairs the spec research used (160×160→480×640, 120×160→1080×1920, 160×128→375×500,
  160×160→640×640, 96×160→333×517), with letterbox meta built by `fpp.Letterbox` for the same input size; boxes from
  `meta.to_original`. Pixel criterion (ambiguous within `1e-5` of 0). Also assert the meta geometry equals
  Ultralytics `letterbox_span` for each case. Run. Expected: PASS.
- [ ] **Step 6: Commit** `feat: fpp.masks_from_prototypes (Ultralytics process_mask_native rule)`.

### Task 6: paste_masks (Mask R-CNN)

**Files:**
- Modify: `python/fastpipo/_decode.py`, `src/core/masks.cpp`, `include/fastpipo/masks/decode.hpp`,
  `src/bindings/module.cpp`, `python/fastpipo/__init__.py`
- Test: `tests/python/test_paste_masks.py`, `tests/python/golden/test_paste_masks_golden.py` (torchvision; skips)

**Interfaces:**
- Consumes: Task 3 `bilinear_axis`, `bilinear`; Task 2 crops.
- Produces: `paste_masks(masks, boxes, image_shape, *, threshold, output="dense")`; C++ `paste(...)` taking the
  padded maps, int64 expanded boxes and the threshold.

- [ ] **Step 1: Write the failing tests** in `test_paste_masks.py` against a NumPy reference (pad 1, float32 box
  expansion by `(M + 2) / M`, `astype(np.int64)` truncation, `bilinear_reference.resize` to `(h, w)`, paste with the
  spec's slice rule, `> threshold`):
  - `test_matches_reference` (random 28×28 probabilities, 50 boxes in a 480×640 image), `(N, 1, M, M)` input accepted.
  - `test_boxes_outside_image`: partly outside on every side (clipped), fully outside on the negative side (empty, no
    error) (Review Focus).
  - `test_tiny_box` (`x2 - x1 < 1` gives `w = 1`), `test_crop_equals_dense`, `test_empty_n`.
  - Validation: non-square maps, missing threshold (`TypeError`), NaN, bad `image_shape` → `ValueError`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Box expansion in NumPy float32 in torchvision's operation order (read
  `torchvision/models/detection/roi_heads.py:378` `expand_boxes`); the builder verifies the int boxes against
  `expand_boxes` on 10,000 random boxes in the golden test.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Write the golden test**: `paste_masks_in_image(masks[:, None], boxes, (H, W), padding=1) > 0.5`
  equals `paste_masks(..., threshold=0.5)` under the pixel criterion, on 300 masks at 480×640 and on boxes in
  float32; expanded int boxes equal `expand_boxes` bit for bit. Run. Expected: PASS.
- [ ] **Step 6: Commit** `feat: fpp.paste_masks (torchvision paste_masks_in_image rule)`.

### Task 7: Mask NMS, NMM and soft-NMS

**Files:**
- Create: `include/fastpipo/masks/overlap.hpp`, `tests/python/test_mask_merge_cases.py`,
  `tests/python/golden/test_mask_merge_golden.py`, `tests/python/property/test_mask_merge_properties.py`
- Modify: `src/core/masks.cpp`, `tests/cpp/test_masks.cpp`, `src/bindings/module.cpp`, `python/fastpipo/_api.py`
  (`masks=` on `nms`, `nms_result`, `greedy_nmm`; `nmm` unchanged), `python/fastpipo/_soft_nms.py`,
  `python/fastpipo/_result.py` (`MergeResult.masks`, `SoftNmsResult.masks`, default None)

**Interfaces:**
- Consumes: Task 2 `CropSet`, `_as_crops`, `_like_input`, `tight_boxes`; existing `_core.sv_pairs_f64` (candidate
  pairs on boxes), `_core.sv_decay_sum_f64`, the tie rule used by supervision-mode functions in `_api.py`.
- Produces (C++):
  ```cpp
  enum class CountType { F32, F64 };  // F32 when image_h * image_w <= 2**24
  // overlap of crops a and b as supervision computes it, returned widened to double
  double mask_overlap(const CropSet& c, std::size_t a, std::size_t b, Metric m, CountType t);
  std::vector<double> pair_overlaps(const CropSet& c, const std::int64_t* i, const std::int64_t* j, std::size_t e,
                                    Metric m);
  struct MaskGroups { std::vector<std::int64_t> indptr, indices; OwnedCrops unions; };  // groups in output order
  MaskGroups mask_nmm(const CropSet& c, const std::int64_t* rank /* tie-rule order */, const std::int64_t* class_ids,
                      Metric m, double thr);
  ```
  Bindings: `_core.mask_pair_overlaps(crops..., i, j, metric) -> float64 (E,)`, `_core.mask_nmm(crops..., rank,
  class_ids|None, metric, thr) -> (indptr, indices, u_data, u_indptr, u_offsets, u_shapes)`.
- Produces (Python): `nms(..., masks=None)`, `greedy_nmm(..., masks=None)`, `soft_nms(..., masks=None)`; results:
  `MergeResult.masks` (dense or `CropMasks`, input form; for `greedy_nmm` the merged masks per output row, for
  `nms_result` the kept rows), `SoftNmsResult.masks` (the `keep` rows in `keep` order).

- [ ] **Step 1: Write the failing C++ tests**: overlap of two 3×3 crops sharing 4 pixels is `4 / 14` (IoU, float32
  quotient widened) and `4 / 9` (IoS); the F64 count type gives the float64 quotient; `mask_nmm` on three masks with
  pairwise IoU 0.25, 0.176 and 0 between the outer two forms one group `{0, 1, 2}` at threshold 0.13 (transitive)
  and two groups at 0.2.
- [ ] **Step 2: Run** ctest. Expected: FAIL.
- [ ] **Step 3: Implement** `overlap.hpp` + `masks.cpp` + bindings. Rules from the spec "NMS and merging on masks":
  `union = (area_a + area_b) - inter` in the count type, zero denominator → 0; NMM candidates must satisfy
  `overlap >= thr and overlap > 0` against the OR of the group so far, repeated until no new member; members of one
  round appended in descending rank; per class in ascending class id (one pass when `class_ids` is None). Only pairs
  whose crops' rectangles intersect are examined.
- [ ] **Step 4: Run** ctest and ASan. Expected: PASS.
- [ ] **Step 5: Write the failing Python tests** `test_mask_merge_cases.py`:
  - `test_nms_mask_suppresses_by_mask_not_box`: identical boxes, disjoint masks → both kept; disjoint boxes,
    overlapping masks spilling outside the boxes → suppressed (Review Focus).
  - `test_empty_masks_never_suppress_or_merge` (Review Focus).
  - `test_threshold_operators`: NMS keeps both at `IoU == thr` (strict `>`); NMM merges at `IoU == thr` (`>=`).
  - `test_greedy_nmm_merged_row`: box = envelope, score = `float32(dot(box areas, scores) / sum)` (computed in Python
    with `np.dot` over the group order), class of the first maximum, mask = OR; singletons unchanged.
  - `test_output_form_follows_input`: dense in → dense `masks`, `CropMasks` in → `CropMasks`; identical pixels.
  - `test_semantics_sahi_with_masks_raises` (message names `FastGreedyNMMPostprocess`), `test_nmm_has_no_masks`,
    `test_masks_length_mismatch_raises`, `test_masks_none_unchanged` (existing results bit-identical).
  - `test_soft_nms_masks_keep_rows`: `SoftNmsResult.masks` holds the `keep` rows.
- [ ] **Step 6: Implement** the Python side: `semantics=None` with masks resolves to `"supervision"`; `"sahi"` /
  `"ensemble_boxes"` with masks → `ValueError`. Candidate pairs: `sv_pairs_f64(crops.tight_boxes(), class_ids, IoU)`
  (pairs with positive box intersection), then `mask_pair_overlaps`. NMS selection on those pairs in tie-rule order;
  soft-NMS through the existing `sv_decay_sum_f64` + NumPy `exp` path with mask overlaps as values; NMM through
  `mask_nmm`, merged scores in Python as `_obb.py` does. Run. Expected: PASS.
- [ ] **Step 7: Write the golden tests** `test_mask_merge_golden.py` (distinct scores):
  `mask_non_max_suppression`, `mask_non_max_merge` + `Detections.with_nmm` (dense and `CompactMask`),
  `mask_soft_non_max_suppression`; IoU and IoS; 5- and 6-column; random blobs of 5–200 masks at 64×64 and the
  count-type boundary (`H * W == 2**24` exactly and `4100 × 4100`; few masks to keep it fast) (Review Focus).
  Compare kept sets, groups, merged boxes / scores / masks, decayed scores bit for bit.
- [ ] **Step 8: Write the property tests**: NMS output ⊂ input; NMM groups disjoint and cover all rows; merged mask ==
  OR of members; dense and crop input give identical results; permuting the input gives the same result after the
  tie rule.
- [ ] **Step 9: Run** the new files, the NumPy 1.26 venv on them, then the full suite in the background. Expected:
  PASS.
- [ ] **Step 10: Commit** `feat: mask NMS, NMM and soft-NMS with supervision semantics`.

### Task 8: merge_tiles with masks and the supervision adapter

**Files:**
- Modify: `python/fastpipo/_tiles.py`, `python/fastpipo/supervision.py`, `src/core/masks.cpp`,
  `include/fastpipo/masks/crops.hpp` (`shift_clip`), `src/bindings/module.cpp`,
  `tests/python/golden/test_adapter_supervision.py` (mask cases now go through FastPiPo; delete assertions that masks
  delegate)
- Test: `tests/python/test_merge_tiles_masks.py`, `tests/python/golden/test_adapter_supervision_masks.py`

**Interfaces:**
- Consumes: Task 7 functions; Task 2 bridge.
- Produces (C++): `OwnedCrops shift_clip(const CropSet& c, const std::int32_t* dx, const std::int32_t* dy,
  std::int32_t out_h, std::int32_t out_w)` (per mask offsets; clipped; fully outside → empty crop); binding
  `_core.shift_crops(...)`.
- Produces (Python): `merge_tiles(..., masks=None, image_shape=None)`; `with_nms`, `with_nmm`, `with_soft_nms`
  accept masked `Detections`.

- [ ] **Step 1: Write the failing tests** `test_merge_tiles_masks.py`:
  - `test_masks_require_image_shape` and supervision semantics; `method="nmm"` / `"wbf"` with masks → `ValueError`.
  - `test_tile_list_forms`: list length ≠ `T`, mixed dense / `CropMasks` entries, dense tile shape not matching the
    tile's own mask size → `ValueError`.
  - `test_border_clip`: a tile mask shifted past `image_shape` is clipped; one fully outside is empty (Review Focus).
  - `test_soft_nms_returns_moved_masks`, `test_nms_returns_kept_masks`.
- [ ] **Step 2: Implement** `shift_clip` and the `_tiles.py` path (dense tiles converted with `from_dense` per tile,
  shifted, concatenated, merged with Task 7, returned in the input form). Run. Expected: PASS.
- [ ] **Step 3: Write the failing golden tests** `test_adapter_supervision_masks.py`:
  - `with_nms`, `with_nmm`, `with_soft_nms` vs supervision's own methods on dense and `CompactMask` masks, IoU/IoS,
    class-agnostic or not: equal `xyxy`, `confidence` (values and dtype), `class_id`, `data`, and masks (dense:
    `array_equal`; compact: `to_dense`, `offsets`, crop shapes equal supervision's, including union crops from
    `_compact_mask_union`).
  - uint8 dense masks are still delegated (same result as supervision).
  - A real `sv.InferenceSlicer` with a callback returning masked `Detections` (random blobs per tile, distinct
    scores), `compact_masks` off and on, `overlap_filter=NONE`, then `fastpipo.supervision.with_nmm` / `with_nms`,
    equals the slicer with its own filter; and `fpp.merge_tiles(masks=...)` on the per-tile outputs equals it too.
- [ ] **Step 4: Implement** the adapter: `_fast_path` accepts masks that are dense `bool` or `CompactMask`; convert
  with `from_compact_mask`; rebuild output masks in the input type (`to_compact_mask` for compact; union crops must
  equal supervision's, read `_compact_mask_union` for how the crop is chosen). Run. Expected: PASS.
- [ ] **Step 5: Update** the old delegation assertions in `test_adapter_supervision.py`; run the golden folder.
  Expected: PASS.
- [ ] **Step 6: Commit** `feat: merge_tiles and the supervision adapter on masks`.

### Task 9: SAHI drop-in with masks

**Files:**
- Modify: `python/fastpipo/sahi.py`, `tests/python/golden/test_adapter_sahi.py` (`test_masks_are_delegated_to_sahi`
  becomes an equality test), `tests/python/golden/test_adapter_sahi_methods.py`
  (`test_small_inputs_pass_through_and_masks_delegate`)
- Test: `tests/python/golden/test_adapter_sahi_masks.py`

**Interfaces:**
- Consumes: existing `_FastPostprocess`, `_FastMergePostprocess._run` (groups); SAHI's
  `sahi.postprocess.utils.merge_object_prediction_pair` and the loop in `sahi/postprocess/combine.py` (`_apply_merge`,
  around line 312).
- Produces: `FastGreedyNMMPostprocess`, `FastNMMPostprocess`, `FastNMSPostprocess` accept predictions with masks.

- [ ] **Step 1: Write the failing golden tests**: predictions with masks (`ObjectPrediction(..., segmentation=...)`
  from random blobs including a hole and a 1-pixel line) through each Fast class and SAHI's own class with the same
  settings (`match_metric`, `class_agnostic`, `match_threshold`, both `recheck_match` values for NMM): equal lengths,
  order, boxes, scores, categories and `mask.bool_mask`; a mix of masked and unmasked predictions follows SAHI's
  behavior (equal results or the same exception).
- [ ] **Step 2: Implement**: when any prediction has a mask, run the FastPiPo grouping as today, then build each
  output with `merge_object_prediction_pair` applied in the order SAHI's `_apply_merge` applies it (keeper first, then
  members in SAHI's order; NMM also re-checks per `recheck_match`). NMS returns the selected predictions unchanged.
- [ ] **Step 3: Run** the new and updated golden files. Expected: PASS.
- [ ] **Step 4: Run** the full suite in the background. Expected: PASS.
- [ ] **Step 5: Commit** `feat: SAHI drop-in classes handle masks through SAHI's own mask merge`.

### Task 10: Benchmarks, docs, version 0.8.0

**Files:**
- Create: `benchmarks/python/bench_masks.py`, `benchmarks/python/summarize_v0_8.py`,
  `benchmarks/results/v0.8/README.md` + JSON
- Modify: `README.md`, `CHANGELOG.md`, `docs/decisions.md`, `docs/semantics.md`, `docs/architecture.md`,
  `.kiro/steering/product.md`, `.kiro/steering/structure.md`, version files (`pyproject.toml`,
  `python/fastpipo/__init__.py`, `src/bindings/module.cpp` `version()`, `CITATION.cff`,
  `tests/python/test_greedy_nmm_validation.py`)

- [ ] **Step 1: Benchmarks** per the spec "Benchmarks" section (three levels, median and p95, machine specs,
  library versions, thread count). The end-to-end run uses `sv.InferenceSlicer` with a segmentation model
  (download weights to an ignored path; never commit them); a COCO model is labeled as undercounting. Report where
  FastPiPo is not faster.
- [ ] **Step 2: Docs.** `docs/decisions.md` rows listed in the spec "Docs and records" (dated 6 Dec 2026 or the
  date of the work); `docs/semantics.md`: every rule of the spec plus the pixel criterion and the SAHI hole / thin-line
  measurement; `docs/architecture.md`: the masks layer; README: a post-processing section for classifiers, semantic
  and instance masks, with the known differences (`process_mask_local`, torchvision outside boxes, SAHI masks via
  SAHI); `product.md`: "Not in v1" no longer lists instance masks, roadmap v0.8 entry; `structure.md`: new files;
  `CHANGELOG.md` 0.8.0 (unreleased, no date).
- [ ] **Step 3: Version 0.8.0** in all files listed above; `python -c "import fastpipo; print(fastpipo.__version__, fastpipo._core.version())"`
  prints `0.8.0 0.8.0`.
- [ ] **Step 4: Verify**: full Python suite, ctest, ASan, NumPy 1.26 venv on the new test files, the
  `-DFASTPIPO_NO_DISPATCH` build. Expected: all PASS. Check `git status` for weights, datasets, `secret/` or home paths.
- [ ] **Step 5: Commit** `docs: v0.8 benchmarks, docs and version 0.8.0`.
