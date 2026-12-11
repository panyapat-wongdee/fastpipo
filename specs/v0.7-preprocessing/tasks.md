# Implementation plan: v0.7 — preprocessing for every model family

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fpp.Preprocessor` turns one image or a list of images into a model-ready batch (resize, pad, channel order,
normalize, dtype, layout) and returns a `BatchMeta` that maps HBB/OBB boxes back to the original image; version 0.7.0,
not released.

**Architecture:**
- Python computes everything that is per image and cheap: validation, geometry (sizes, pads, crop), cv2 resize,
  per-channel constants arranged by `output_order`, the normalized pad values, batch padding, metadata.
- One C++ kernel per (input dtype, output dtype) pair writes a resized HWC view into its slot of the output batch:
  channel selection, `(x / divisor - mean) / std` in float32, optional quantize, pad fill, NCHW or NHWC.
- cv2 is imported lazily inside the resize step only; the kernel and `resize=None` paths work without it.

**Tech Stack:** C++17, nanobind, Catch2, Python 3.10+, NumPy 1.26/2.x, cv2 (`opencv-python==5.1.0.95`), pytest,
hypothesis. Golden references (skipped when absent): torch/torchvision, ultralytics 8.4.222 (run only, never imported by
the package, never copied).

**Spec:** `.kiro/specs/v0.7-preprocessing/design.md` (approved 5 Dec 2026). Read it before every task. Where a real
reference run disagrees with the spec's description of that reference, the run wins: fix the spec in the same commit
and say so in the commit message.

## Global Constraints

- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH` (system cmake is 3.16). NumPy 1.26 check:
  `/tmp/np126/bin/python -m pip install --no-build-isolation .` (not editable), then run the new test files with it.
- Rebuild after C++ changes: `python -m pip install -e . --no-build-isolation -q`.
- C++ tests: `cmake --build build/cpp -j && ctest --test-dir build/cpp --output-on-failure`; sanitizers:
  `cmake --build build/asan -j && ./build/asan/tests/cpp/fastpipo_tests`.
- Full Python suite (~15 min, run in the background and poll): `python -m pytest -q -p no:cacheprovider tests/python`.
  Run it after Task 5 and Task 6 only.
- Commits: `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. English only.
  Never push, never tag. Never add `secret/`, weights, datasets or home paths.
- No Python or nanobind headers in `include/`; no OpenCV anywhere in C++; no NumPy C API.
- Runtime dependency stays `numpy>=1.26`. cv2 missing: `ImportError` naming `opencv-python` and
  `opencv-python-headless`, raised only when a resize mode actually resizes.
- Channel orders have no default. Presets bind `divisor`, `mean`, `std` only. Nothing silent (no default order, no
  silent gray expansion, no clipping of values or boxes).
- Every float output equals the NumPy reference `((x.astype(f32) / f32(divisor)) - f32(mean)) / f32(std)` bit for bit.
- Logging: debug messages through `logging.getLogger("fastpipo")`, as `_api.py`.

## Review Focus

- **Negative or odd strides.** `img[..., ::-1]` (the common BGR→RGB view), `img[:, ::-1]`, `img[::2]` must give the
  same output as `np.ascontiguousarray` of the same view. Test in Task 1 (kernel) and Task 5 (`Preprocessor`).
- **Rounding to zero.** A 1×4000 or 4000×1 image under `Letterbox(640)`, `ResizeShorter(800, max_size=1333)` and
  `Resize` must give resized sides ≥ 1 and correct meta, not a cv2 error. Test in Task 3.
- **Mixed batches.** A list mixing gray and color images, or uint8 and uint16 images: `ValueError` naming the index.
  Test in Task 5.
- **float16 overflow.** `divisor=1`, `std=1e-3` on uint8 gives values above 65504; output must be `inf` exactly where
  NumPy's `astype(np.float16)` gives `inf`, and subnormals must match. Test in Task 1.
- **Odd pads with `center=True`.** `dw` odd: left gets `dw // 2`, right the rest, and `meta.to_original` uses the left
  pad, verified against an Ultralytics run on an odd case. Test in Task 3 (geometry) and Task 4 (round trip).

---

### Task 1: C++ pack kernel and binding

**Files:**
- Create: `include/fastpipo/preprocess/pack.hpp`, `tests/cpp/test_pack.cpp`
- Modify: `tests/cpp/CMakeLists.txt` (add `test_pack.cpp`), `src/bindings/module.cpp`
- Test: `tests/python/test_pack_kernel.py`

**Interfaces:**
- Produces (C++, `namespace fastpipo::preprocess`):
  ```cpp
  struct PackParams {
      int out_channels;                 // 1..4
      int src_channel[4];               // source channel per output channel (gray replication: 0,0,0)
      float divisor[4], mean[4], stdv[4];  // per output channel
      bool quantize; float q_scale; int q_zero_point;
      bool nchw;
  };
  template <class In, class Out>
  void pack(const In* src, std::ptrdiff_t s_row, std::ptrdiff_t s_col, std::ptrdiff_t s_ch,  // strides in elements
            int h, int w, Out* dst, int out_h, int out_w, int off_y, int off_x,
            const Out* pad /* out_channels values, already in output units */, const PackParams& p);
  std::uint16_t float_to_half(float v);  // round to nearest even, inf/NaN/subnormal as IEEE 754
  ```
  `In` ∈ `uint8_t`, `uint16_t`, `float`; `Out` ∈ `float`, `std::uint16_t` (float16 bits), `uint8_t`, `int8_t`. For integer
  `Out` without `quantize` the float value is cast (Python guarantees it is an exact integer in range). With
  `quantize`: `clamp(std::nearbyint(y / q_scale) + q_zero_point)` to the `Out` range, computed in float.
- Produces (Python): `_core.pack_<in>_<out>(src, dst, off_y, off_x, src_channel, divisor, mean, std, pad, quantize,
  q_scale, q_zero_point, nchw)` with `<in>` ∈ `u8, u16, f32`, `<out>` ∈ `f32, f16, u8, i8`. `src` is `(h, w, c)` with any
  strides (nanobind ndarray without `c_contig`; byte strides converted to element strides); `dst` is a writable
  C-contiguous `(C, H, W)` or `(H, W, C)` array (float16 passed as `dst.view(np.uint16)`). The binding checks
  `off_y + h ≤ H`, `off_x + w ≤ W`, `src_channel[k] < c`, lengths of the per-channel lists, and releases the GIL.

- [ ] **Step 1: Write failing Catch2 tests** in `test_pack.cpp`: `pack<uint8_t,float>` on a 2×3×3 image into a 4×5 NCHW
  output at offset (1, 1) with `src_channel={2,1,0}` writes `(x/255 - m)/s` at the image cells and `pad[c]` elsewhere;
  the same into NHWC; gray replication `{0,0,0}`; `quantize` to `int8` with `q_scale=1/128.f`, `q_zero_point=0`
  clamps 1.5 to 127 and rounds 0.5/128 to 0 (half-even); `float_to_half` on `0, -0, 1, 65504, 65520 (→ inf), 1e-8
  (subnormal), NaN`.
- [ ] **Step 2: Run** `cmake --build build/cpp -j && ctest --test-dir build/cpp --output-on-failure` → compile error.
- [ ] **Step 3: Implement `pack` and `float_to_half` in `pack.hpp`** (header only; pad fill then image copy, row by
  row; no heap allocation).
- [ ] **Step 4: Run ctest** → PASS; run the ASan build → no report.
- [ ] **Step 5: Write failing Python tests** in `test_pack_kernel.py` against `_numpy_pack` (a helper in the same file:
  float32 formula, `np.rint` for quantize, `astype(np.float16)`): every `<in>_<out>` pair; `src=img[..., ::-1]`,
  `img[:, ::-1]`, `img[::2, ::3]` equal the contiguous copy; float16 overflow and subnormal cases from Review Focus
  (`divisor=1`, `std=1e-3`, uint8 0..255), compared with `np.array_equal(a.view(np.uint16), b.view(np.uint16))` after
  mapping NaN; out-of-bounds offset and bad `src_channel` raise `ValueError`.
- [ ] **Step 6: Run** `python -m pytest -q tests/python/test_pack_kernel.py` → FAIL (`_core` has no `pack_u8_f32`).
- [ ] **Step 7: Add the 12 bindings** in `module.cpp` (one template, 12 `m.def`).
- [ ] **Step 8: Rebuild, run the test file** → PASS.
- [ ] **Step 9: Commit** `feat: C++ pack kernel for preprocessing (channel order, normalize, quantize, pad, layout)`.

### Task 2: Normalize and Quantize

**Files:**
- Create: `python/fastpipo/_normalize.py`
- Test: `tests/python/test_normalize_cases.py`

**Interfaces:**
- Produces:
  ```python
  class Normalize:
      def __init__(self, divisor: float = 1.0, mean=0.0, std=1.0): ...   # scalar or tuple in output order
      @classmethod
      def preset(cls, name: str, output_order: str) -> "Normalize": ...
      @classmethod
      def per_image(cls, *, per_channel: bool = True, eps: float = 1e-6) -> "Normalize": ...
      is_per_image: bool
      def constants(self, out_channels: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...  # float32 (C,) each
      def image_constants(self, valid: np.ndarray) -> tuple[...]: ...  # per-image: float64 stats -> float32, std=max(std,eps)
      def to_dict(self) -> dict: ...; @classmethod from_dict(cls, d) -> "Normalize"
  class Quantize:
      def __init__(self, scale: float, zero_point: int): ...
  PRESETS: dict[str, tuple[float, dict, dict]]   # name -> (divisor, {"r","g","b"} mean, {"r","g","b"} std)
  def resolve_normalize(normalize: str | Normalize, output_order: str) -> Normalize: ...
  ```
  Preset values exactly as the spec table (`divisor` 255 or 1). `preset` on `output_order="gray"` works only for
  presets whose three colors are equal, else `ValueError`.

- [ ] **Step 1: Write failing tests**: `Normalize.preset("imagenet", "bgr").constants(3)` gives mean
  `float32([0.406, 0.456, 0.485])`; `"caffe"` with `"rgb"` gives `[123.675, 116.28, 103.53]` and with `"bgr"` the
  reverse; `preset("imagenet", "gray")` raises `ValueError`; `preset("unit", "gray").constants(1)` is
  `([255], [0], [1])`; unknown preset name lists the valid names; `Normalize(std=0)`, `Normalize(divisor=-1)`,
  `Normalize(mean=(1, 2))` with 3 channels, NaN mean → `ValueError`; `per_image` on a 2×2×3 float array gives the
  float64 stats cast to float32 and `std` floored at `eps`; `Quantize(0, 0)` → `ValueError`; `to_dict`/`from_dict`
  round-trip equals for preset, custom and per-image.
- [ ] **Step 2: Run** `python -m pytest -q tests/python/test_normalize_cases.py` → FAIL (import error).
- [ ] **Step 3: Implement `_normalize.py`.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: Normalize presets, custom constants, per-image statistics and Quantize`.

### Task 3: Resize modes and geometry

**Files:**
- Create: `python/fastpipo/_resize.py`
- Test: `tests/python/test_resize_geometry.py`, `tests/python/golden/test_resize_geometry_golden.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class Geometry:
      resized_shape: tuple[int, int]      # (h, w) after cv2.resize
      crop: tuple[int, int]               # (x, y) offset into the resized image
      valid_shape: tuple[int, int]        # (h, w) copied into the output
      pad: tuple[int, int, int, int]      # (left, top, right, bottom) of this mode, before batch padding
      fixed_output: tuple[int, int] | None  # output (h, w) when it does not depend on the image, else None
  class Resize:      def __init__(self, size, *, interpolation=None)
  class Letterbox:   def __init__(self, size, *, square=True, stride=32, pad_value=114, center=True, scaleup=True, interpolation=None)
  class ResizeShorter: def __init__(self, short, *, max_size=None, stride=1, pad_value=0, interpolation=None)
  class ResizeCrop:  def __init__(self, short, crop, *, interpolation=None)
  class NoResize:    def __init__(self, *, stride=1, pad_value=0)
  # every mode:
  def geometry(self, h: int, w: int) -> Geometry
  def resize(self, img: np.ndarray, geom: Geometry) -> np.ndarray   # cv2.resize, lazy import; NoResize returns img
  stride: int; pad_value: float | tuple | str      # "mean" allowed
  def to_dict(self) -> dict; from_dict(d) (module function `resize_from_dict`)
  ```
  `interpolation=None` means `cv2.INTER_LINEAR`, resolved at resize time; stored as an int in `to_dict` (1).
  Rules exactly as the spec "Resize modes", plus: every resized side is `max(1, ...)`; `size`, `short`, `crop`,
  `stride`, `max_size` must be positive ints (`(h, w)` tuples where the spec allows), else `ValueError`;
  `max_size < short` → `ValueError`; `ResizeCrop` crop larger than the resized image → `ValueError` at `geometry`.

- [ ] **Step 1: Write failing tests** (`test_resize_geometry.py`): `Letterbox(640).geometry(480, 640)` → resized
  `(480, 640)`, pad `(0, 80, 0, 80)`; `Letterbox(640, square=False, stride=32).geometry(480, 640)` → pad
  `(0, 0, 0, 0)`; `Letterbox(650, square=False).geometry(433, 650)` → output height `433 + (650 - 433) % 32` (Ultralytics
  rule); odd `dw` gives `left = dw // 2`; `center=False` puts all pad right/bottom; `scaleup=False` on 100×100 keeps
  100×100; `ResizeShorter(800, max_size=1333).geometry(480, 640)` → `(800, 1067)` and `.geometry(400, 1600)` →
  `(333, 1333)` (Detectron2 rule, float64, `int(v + 0.5)`); `ResizeCrop(256, 224).geometry(480, 640)` → resized
  `(256, 341)`, crop `(round(117 / 2), 16)` = `(58, 16)`; 1×4000 and 4000×1 under every mode → sides ≥ 1; validation
  errors listed above; `NoResize().geometry(h, w)` → identity; cv2 missing (monkeypatch `sys.modules["cv2"] = None`)
  → `ImportError` naming both packages on `resize`, but `geometry` still works.
- [ ] **Step 2: Write failing golden tests** (`golden/test_resize_geometry_golden.py`, `pytest.importorskip` for
  `ultralytics` and `torchvision`): for 40 shapes including odd `dw`/`dh`, 1×N, N×1, `size` not a multiple of `stride`,
  run Ultralytics `LetterBox(new_shape, auto=not square, scaleup=..., center=..., stride=...)` on a random uint8 image
  and compare output shape, the location of the pad (rows/cols equal to 114) and the padded image bytes with
  FastPiPo's `geometry` + `resize` + NumPy pad. torchvision: `Resize(256)` + `CenterCrop(224)` on a tensor of the same
  shape gives the same output size and FastPiPo's `crop` equals torchvision's `crop_top/left` rule on 40 shapes.
- [ ] **Step 3: Run both files** → FAIL (import error).
- [ ] **Step 4: Implement `_resize.py`.**
- [ ] **Step 5: Run both files** → PASS. If an Ultralytics run disagrees with the spec rule, the run wins: fix the
  rule and `design.md` in this commit.
- [ ] **Step 6: Commit** `feat: resize modes (Resize, Letterbox, ResizeShorter, ResizeCrop, NoResize) and geometry`.

### Task 4: ImageMeta and BatchMeta

**Files:**
- Create: `python/fastpipo/_meta.py`
- Test: `tests/python/test_meta_cases.py`, `tests/python/property/test_meta_roundtrip.py`

**Interfaces:**
- Consumes: `Geometry` (Task 3) only through the fields below; `_meta.py` does not import `_resize.py`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class ImageMeta:
      orig_shape: tuple[int, int]; resized_shape: tuple[int, int]; scale: tuple[float, float]  # (sx, sy) = new/orig
      crop: tuple[int, int]; pad: tuple[int, int, int, int]; batch_pad: tuple[int, int]; output_shape: tuple[int, int]
      def to_original(self, boxes, *, clip: bool = False) -> np.ndarray
      def to_input(self, boxes) -> np.ndarray
      def to_dict(self) -> dict; @classmethod from_dict(cls, d) -> "ImageMeta"
  class BatchMeta(Sequence[ImageMeta]):
      def __init__(self, images: list[ImageMeta])
      def to_original(self, boxes, *, image_index=None, clip: bool = False) -> np.ndarray
      def to_input(self, boxes, *, image_index=None) -> np.ndarray
      def to_dict(self) -> dict; @classmethod from_dict(cls, d) -> "BatchMeta"
  ```
  `pad` includes `batch_pad` (right, bottom). `to_original`: `x = (x - pad_left + crop_x) / sx`,
  `y = (y - pad_top + crop_y) / sy` on every x/y coordinate of HBB `(N, 4)` or OBB `(N, 4, 2)`; float32/float64 kept,
  other dtypes → float32 with a debug log; NaN/inf → `ValueError`; other shapes → `ValueError`. `clip=True` on OBB →
  `NotImplementedError`. `image_index` int array `(N,)`; omitted with more than one image or out of range →
  `ValueError`. N = 0 returns an empty array of the same shape.

- [ ] **Step 1: Write failing tests**: a letterbox meta (orig 480×640, scale 1.0, pad top 80) maps `[0, 80, 640, 560]`
  to `[0, 0, 640, 480]`; an odd-pad meta maps with the left pad; a crop meta adds the crop offset; OBB corners map
  per point; `clip=True` clamps HBB to `[0, w] × [0, h]` and raises `NotImplementedError` on OBB; batch of 2 with
  `image_index=[1, 0]` uses each image's meta; missing `image_index` with 2 images, index 2, float index → `ValueError`;
  `to_dict()` is JSON-serializable (`json.dumps`) and `from_dict(to_dict())` equals the original.
- [ ] **Step 2: Write the failing property test**: hypothesis over metas and float64 boxes,
  `to_original(to_input(b))` ≈ `b` (`rtol=1e-12`) and float32 boxes stay float32.
- [ ] **Step 3: Run** both files → FAIL.
- [ ] **Step 4: Implement `_meta.py`.**
- [ ] **Step 5: Run** → PASS.
- [ ] **Step 6: Commit** `feat: ImageMeta and BatchMeta map boxes between model input and original image`.

### Task 5: Preprocessor

**Files:**
- Create: `python/fastpipo/_preprocess.py`
- Modify: `python/fastpipo/__init__.py` (export `Preprocessor`, `Resize`, `Letterbox`, `ResizeShorter`, `ResizeCrop`,
  `NoResize`, `Normalize`, `Quantize`, `ImageMeta`, `BatchMeta`)
- Test: `tests/python/test_preprocess_cases.py`, `tests/python/test_preprocess_validation.py`,
  `tests/python/golden/test_preprocess_golden.py`

**Interfaces:**
- Consumes: `_core.pack_<in>_<out>` (Task 1), `resolve_normalize`, `Normalize`, `Quantize` (Task 2), the resize modes
  and `Geometry` (Task 3), `ImageMeta`, `BatchMeta` (Task 4).
- Produces:
  ```python
  class Preprocessor:
      def __init__(self, *, resize, normalize, input_order: str, output_order: str, gray_to_3ch: bool = False,
                   layout: str = "nchw", dtype: str = "float32", quantize: Quantize | None = None)
      def __call__(self, images, *, out: np.ndarray | None = None) -> tuple[np.ndarray, BatchMeta]
      def output_shape(self, images) -> tuple[int, ...]   # for allocating `out=`
      def to_dict(self) -> dict; @classmethod from_dict(cls, d) -> "Preprocessor"
  ```
  `resize`, `normalize`, `input_order`, `output_order` have no defaults (missing → `TypeError` from Python itself).
  Construction validates the combination rules of the spec (orders, gray, uint8/int8 rules, `pad_value="mean"` with
  uint8 raw). Per call: input type (ndarray or PIL; torch/CuPy → `TypeError`), channel count vs `input_order`, PIL mode
  vs `input_order`, dtype ∈ uint8/uint16/float32, NaN/inf, zero size, uint16 > 255 with raw uint8 output, mixed
  channel counts or dtypes in a list (`ValueError` naming the index). Then per image: `geometry`, `resize`, crop view,
  constants (per-image stats over the valid pixels), normalized pad values computed with the same float32 NumPy
  formula (`"mean"` → exactly 0, or `zero_point` with quantize), batch output size (max over images rounded up to
  `stride`), `pack`, `ImageMeta`.

- [ ] **Step 1: Write failing tests** (`test_preprocess_cases.py`) against `_reference_preprocess` (a NumPy-only helper
  in the test file: `geometry` + `resize` from Task 3, then crop, `np.pad` with the pixel pad, channel reorder, float32
  formula, quantize, cast, transpose): output bit-equal for every mode × preset subset (`none`, `unit`, `imagenet`,
  `caffe`, `per_image`) × `layout` × `dtype` × order pairs (`bgr→rgb`, `rgb→rgb`, `bgra→rgb`, `gray→gray`,
  `gray→rgb` with `gray_to_3ch`); `pad_value=(0, 114, 255)` lands per output channel; `pad_value="mean"` gives 0.0
  exactly in pad cells; a batch of 480×640 and 640×480 under `ResizeShorter(800, max_size=1333, stride=32)` is padded
  to a multiple of 32 and `meta.batch_pad` is non-zero for the smaller one; `img[..., ::-1]` equals its contiguous
  copy; `out=` gets filled and is returned; an empty list with `Letterbox(640)` gives shape `(0, 3, 640, 640)`;
  `to_dict`/`from_dict` round-trip gives an equal output; end-to-end `meta.to_original` of a box drawn at a known
  place in the input lands at the original place within 1 pixel.
- [ ] **Step 2: Write failing validation tests** (`test_preprocess_validation.py`): every `ValueError`/`TypeError` of
  the spec and Review Focus (missing order, unknown order, 4-channel image with `input_order="bgr"`, gray to rgb
  without `gray_to_3ch`, color to gray, PIL `"RGB"` with `"bgr"`, PIL `"P"`, torch tensor, mixed batch, NaN float image,
  zero-size image, uint16 300 with raw uint8, `dtype="int8"` without quantize, `out=` wrong shape/dtype/non-contiguous,
  empty list with `ResizeShorter`).
- [ ] **Step 3: Write failing golden tests** (`golden/test_preprocess_golden.py`, `importorskip` torch, torchvision,
  ultralytics): torchvision `ToTensor` + `Normalize` (imagenet, clip, signed) on the same cv2-resized RGB uint8 image
  equals FastPiPo with `Resize`, `output_order="rgb"`, `float32`, NCHW, bit for bit; Ultralytics `LetterBox` output
  `/ 255` as float32, transposed to CHW with BGR→RGB, equals FastPiPo `Letterbox` + `unit`; torch float32
  `(x - mean) / std` with Detectron2 caffe constants equals `caffe` with `output_order="bgr"`.
- [ ] **Step 4: Run** the three files → FAIL.
- [ ] **Step 5: Implement `_preprocess.py` and the exports.**
- [ ] **Step 6: Run** the three files → PASS; run them with `/tmp/np126` → PASS.
- [ ] **Step 7: Run the full suite** (background) → all pass.
- [ ] **Step 8: Commit** `feat: fpp.Preprocessor for classifiers, detectors and segmentation models`.

### Task 6: Benchmarks, docs, version 0.7.0

**Files:**
- Create: `benchmarks/python/bench_preprocess.py`, `benchmarks/results/v0.7/README.md` and its JSON
- Modify: `requirements-test.txt` and `pyproject.toml` test extra (add `opencv-python==5.1.0.95`), `.github/workflows/ci.yml`
  only if the NumPy 1.26 branch needs the pin spelled out (it already installs that build with `--no-deps`),
  `README.md` (preprocessing section, roadmap), `docs/semantics.md` (geometry, rounding, normalization formula, the
  mmcv last-bit note), `docs/architecture.md`, `docs/decisions.md` (rows listed in the spec "Docs and records"),
  `.kiro/steering/product.md` (scope, roadmap: 0.8 classification and mask post-processing, 0.9 upstream),
  `.kiro/steering/structure.md` (new files), `CHANGELOG.md` (0.7.0, unreleased), version 0.7.0 in `pyproject.toml`,
  `python/fastpipo/__init__.py`, `src/bindings/module.cpp` `version()`, `CITATION.cff`.

- [ ] **Step 1: Write `bench_preprocess.py`**: kernel level (`_core.pack_u8_f32` vs the NumPy chain on the same resized
  image) and full preprocess (FastPiPo vs the NumPy chain, `cv2.dnn.blobFromImage` where it expresses the same
  operation, torchvision transforms) for `Letterbox(640)`, `ResizeShorter(800, max_size=1333)`, `ResizeCrop(256, 224)`
  on 1920×1080 and 3840×2160 uint8, batch 1 and 8; median and p95, machine specs, library versions, thread count;
  writes JSON. Run it; write the README with the numbers as measured, including where FastPiPo is not faster.
- [ ] **Step 2: Update the docs, steering, records and version files listed above.**
- [ ] **Step 3: Verify**: full suite (background) passes; ctest and ASan pass; `/tmp/np126` new test files pass;
  `grep -rn "0\.6\.0" pyproject.toml python/fastpipo/__init__.py src/bindings/module.cpp CITATION.cff` is empty;
  `git diff --stat` has no `secret/`, weights, datasets or home paths.
- [ ] **Step 4: Commit** `release: prepare 0.7.0 (unreleased): preprocessing benchmarks, docs and records`.
