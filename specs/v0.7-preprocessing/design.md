# Design: v0.7 — preprocessing for every model family

## Intent

Until 0.6.0 FastPiPo covered post-processing only. The roadmap gave v0.7 to "fused CPU preprocessing (letterbox +
normalize + BGR→RGB + HWC→CHW, cuttable)". On 5 Dec 2026 the developer widened and reframed it:

- **Goal: one library that does pre- and post-processing completely, for every model, and is easy and smooth to use.**
  Speed is a by-product, not the selling point. FastPiPo does not try to beat OpenCV at what OpenCV already does.
- **Every model family:** classifiers, detectors and segmentation models. So plain resize, letterbox (square and
  non-square), resize-shorter-side and resize-then-center-crop, many normalizations, and a custom pad value.
- **cv2 may be used** where it is already fast (resizing). FastPiPo adds the single pass that the usual NumPy chain
  does in several passes (pad, channel order, cast, normalize, layout) and the metadata that maps boxes back.
- **Post-processing for classifiers (softmax, top-k) and masks (un-letterbox, argmax) is not in v0.7** (developer
  choice "a"); it comes in the next version and builds on the `meta` object defined here.

Nothing silent: no default channel order, no silent grayscale expansion, no silent clipping.

## Goals

- `fpp.Preprocessor`: configured once, validated once, called on one image or a list of images. Returns a batch array
  and a `BatchMeta`.
- Resize modes `fpp.Resize`, `fpp.Letterbox`, `fpp.ResizeShorter`, `fpp.ResizeCrop`, or `resize=None`.
- Normalization `fpp.Normalize` with named presets, custom constants and per-image statistics; optional int8
  quantization (`fpp.Quantize`).
- `BatchMeta` / `ImageMeta`: map HBB `(N, 4)` and OBB `(N, 4, 2)` boxes between the model input and the original image.
- A C++ kernel (no OpenCV in C++) for the fused pass; cv2 is an optional, lazily imported Python dependency.
- Tests: bit-exact against a NumPy reference; geometry checks against Ultralytics `LetterBox` and torchvision
  `Resize` + `CenterCrop`. Benchmarks at kernel and full-preprocess level. Version 0.7.0.

## Non-goals

- Classification and mask/segmentation post-processing (next version). Keypoints/pose, generic polygons.
- GPU input (torch, CuPy tensors): `TypeError`. Video/YUV/NV12 input. Color → grayscale conversion.
- Augmentation (random crop, flip, color jitter). FastPiPo prepares inference input only.
- Layouts other than `"nchw"` and `"nhwc"` (unbatched = `x[0]`, a view; blocked layouts are converted by runtimes).
- Re-implementing resize interpolation in C++. Matching PIL or torchvision antialiased resize pixels.
- Multi-threading inside one call (cv2 has its own threads; the kernel releases the GIL).

## Anti-goals

- A default that guesses the channel order, or a preset that changes the channel order behind the user's back.
- Copying code from Ultralytics (AGPL-3.0). Geometry rules are written from their description; Ultralytics is run in
  tests only, never imported by the package.
- Linking OpenCV into the C++ library or making cv2 a required dependency (runtime stays `numpy>=1.26`).

## Constraints

- C++17, nanobind, no NumPy C API, no Python headers in `include/` or `src/core/` (`tech.md`, `structure.md`).
- cv2 ≥ 4.5 (Apache-2.0), imported lazily. No `fastpipo[...]` extra for it: `opencv-python` and
  `opencv-python-headless` both provide `cv2` and conflict, so the user picks one. The `ImportError` names both.
  `requirements-test.txt` pins `opencv-python==5.1.0.95`, the build sahi 0.14.1 already pulls in and CI already
  installs (corrected while planning: a second, headless pin would conflict with it).
- NumPy 1.26 and 2.x, Python 3.10+, x86-64 and aarch64 (CI as today).

## Approaches considered

1. **One function with every parameter** (`fpp.preprocess(img, size=..., ...)`): easiest first call, but re-validates
   on every call, repeats arguments, and has no object to carry config into later post-processing.
2. **A configured object, reused** (`fpp.Preprocessor(...)`, chosen): validated once, reusable, serializable, holds
   precomputed tables, and gives the next version's post-processing a place to attach.
3. **A list of transforms like torchvision `Compose`**: most flexible, but steps can be ordered wrongly (normalize
   before pad), fusion is hard, and it duplicates torchvision/albumentations.

The developer chose 2.

## Public API

```python
pre = fpp.Preprocessor(
    resize=fpp.Letterbox(640, square=False, stride=32, pad_value=114),
    normalize="imagenet",            # or fpp.Normalize(...), fpp.Normalize.per_image(...)
    input_order="bgr",               # required, no default
    output_order="rgb",              # required, no default
    gray_to_3ch=False,
    layout="nchw",
    dtype="float32",
    quantize=None,                   # fpp.Quantize(scale, zero_point) for int8 output
)
x, meta = pre(img_or_list, out=None)
boxes = meta.to_original(boxes, image_index=idx)   # idx optional when the batch has one image
```

### Channel order (decided by the developer)

- `input_order` ∈ `"rgb"`, `"bgr"`, `"rgba"`, `"bgra"`, `"gray"`; `output_order` ∈ `"rgb"`, `"bgr"`, `"gray"`. Both
  keyword-only and required. The swap happens inside the fused pass.
- A 4-channel image needs `"rgba"` / `"bgra"`; alpha is dropped because the user named it (my call).
- The image's channel count must match `input_order` (3, 4, or 1 / 2-D for gray); else `ValueError`.
- PIL images are read with `np.asarray`; a PIL mode that contradicts `input_order` (e.g. mode `"RGB"` with
  `input_order="bgr"`) raises `ValueError`. Other PIL modes (`"P"`, `"I;16"`, ...) raise `ValueError` asking for
  conversion (my call).
- Gray input: `output_order="gray"` gives 1 channel. `output_order="rgb"`/`"bgr"` requires `gray_to_3ch=True`, else
  `ValueError` naming the option. Color input with `output_order="gray"`: `ValueError` (non-goal).

### Normalization (decided by the developer)

Every constant normalization is `y = (x / divisor - mean) / std`, computed in float32 in that order: the pixel is
cast to float32, divided by `divisor`, then `mean` is subtracted and the result divided by `std` (developer decision
after the builder check, 5 Dec 2026: division, not multiplication by `1/255`, so the output equals torchvision
`ToTensor` + `Normalize`, Ultralytics `/ 255` and Detectron2 `(x - pixel_mean) / pixel_std` bit for bit). mmcv's
`imnormalize` multiplies by `1 / std` computed in float64, so `imagenet_255` can differ from mmdet in the last bit
(corrected while planning; documented, not tested as equal).

- **Presets** bind `divisor`, `mean`, `std` only, stored per color (R, G, B) and arranged by `output_order`. They do not
  bind channel order, resize, pad or dtype. Names are by value set, not by framework.

| preset | divisor | mean (R, G, B) | std (R, G, B) |
|---|---|---|---|
| `"none"` | 1 | 0 | 1 |
| `"unit"` | 255 | 0 | 1 |
| `"signed"` | 255 | 0.5 | 0.5 |
| `"imagenet"` | 255 | 0.485, 0.456, 0.406 | 0.229, 0.224, 0.225 |
| `"imagenet_255"` | 1 | 123.675, 116.28, 103.53 | 58.395, 57.12, 57.375 |
| `"caffe"` | 1 | 123.675, 116.28, 103.53 | 1 |
| `"clip"` | 255 | 0.48145466, 0.4578275, 0.40821073 | 0.26862954, 0.26130258, 0.27577711 |

- **Custom:** `fpp.Normalize(divisor=1.0, mean=0.0, std=1.0)`; `mean`/`std` are a scalar or a tuple in **output order**.
  No mixing of a preset name with overrides. `fpp.Normalize.preset(name, output_order)` returns the arranged object for
  inspection or editing. `divisor` or `std` ≤ 0, NaN or inf, or a tuple length that does not match the output channels:
  `ValueError` at construction.
- Gray (1-channel output) with a preset whose colors differ (`imagenet`, `imagenet_255`, `caffe`, `clip`):
  `ValueError`. `none`, `unit`, `signed` work on gray.
- **Per image:** `fpp.Normalize.per_image(per_channel=True, eps=1e-6)`. Mean and population std (ddof 0) are computed
  in float64 over the valid (resized, unpadded, cropped) pixels, cast to float32, then
  `y = (x - mean) / max(std, eps)`. The pad value is normalized with the same statistics.
- **Quantize:** `fpp.Quantize(scale, zero_point)`, only with `dtype="int8"` (and `"uint8"`):
  `q = clip(round_half_even(y / scale) + zero_point)` (`scale` here is the quantization scale). `dtype="uint8"` without `quantize` requires
  `normalize="none"` and integer input (raw pixels); `dtype="int8"` without `quantize`: `ValueError`.
- Presets are fixed value sets for every input dtype (`"unit"` divides by 255 for `uint16` and `float32` input too);
  other ranges use a custom `Normalize` (my call, following "presets bind values only"). `dtype="uint8"` with
  `normalize="none"` on `uint16` input with a value above 255: `ValueError`, not a clip.
- `dtype` ∈ `"float32"`, `"float16"`, `"uint8"`, `"int8"`. float16 is the float32 result rounded to nearest-even,
  equal to NumPy's `astype(np.float16)`.

### Resize modes

All modes take `interpolation` (a cv2 flag, default `cv2.INTER_LINEAR`, resolved lazily) and resize with
`cv2.resize` on the input image in its own channel order and dtype. Sizes are `int` (square) or `(h, w)`.

- `fpp.Resize(size)`: stretch to `size`.
- `fpp.Letterbox(size, *, square=True, stride=32, pad_value=114, center=True, scaleup=True)`:
  `r = min(H / h, W / w)`, `r = min(r, 1)` if not `scaleup`; resized `(round(h * r), round(w * r))` with Python
  `round`. `square=True` pads to `size`; `square=False` pads each axis by `(size_axis - resized_axis) mod stride` (the
  Ultralytics `auto` rule; when `size` is a multiple of `stride` this is the smallest multiple of `stride` that holds
  the resized image; my call after the builder check). `center=True`: `left = dw // 2`, `right = dw - left` (same for top/bottom); `center=False`: all
  padding right and bottom. This geometry equals Ultralytics `LetterBox` (checked by running it in tests).
- `fpp.ResizeShorter(short, *, max_size=None, stride=1, pad_value=0)`: the Detectron2 `ResizeShortestEdge` rule
  (Apache-2.0; developer decision "a", one rule, no mmdet variant): `s = short / min(h, w)`, the shorter side becomes
  `short` and the longer `s * long`; if `max(newh, neww) > max_size`, both are multiplied by `max_size / max(newh,
  neww)`; then `int(v + 0.5)` per axis, in float64. mmdet can differ by 1 pixel when `max_size` applies. No pad for one image; `stride` and `pad_value` are used by batch padding.
- `fpp.ResizeCrop(short, crop)`: resize the shorter side to `short` (longer side `int(short * long / short_side)`,
  the torchvision rule), then center crop `crop` (`int` or `(h, w)`) with `top = round((h - ch) / 2)` (Python round),
  as torchvision `CenterCrop`. `crop` larger than the resized image: `ValueError` (my call; torchvision pads).
- `resize=None`: no resize. Images may differ in size; the batch is padded (below) with `pad_value=0` and `stride=1`
  unless `fpp.NoResize(stride=..., pad_value=...)` is given (my call).

**pad_value** is a scalar or a tuple in output order, in **pixel units before normalization**, the same unit as the
image. It is written by the fused pass after normalization, so a pad of 114 with `"unit"` becomes 114/255.

`pad_value="mean"` (developer decision after the builder check) pads with the normalization mean, so the normalized
pad is exactly 0, as Detectron2 `ImageList` and mmdet pad normalized tensors with 0. With `Normalize.per_image` the pad
is 0 after normalization; with `Quantize` the stored pad is `zero_point`; with `dtype="uint8"` and `normalize="none"`
it raises `ValueError` (the mean is 0 there and the user should write 0; a non-integer mean cannot be a uint8 pixel).

### Batches (decided by the developer: option "a")

A single image (2-D/3-D array or PIL) gives a batch of 1; a list gives a batch. When output sizes differ (non-square
letterbox, `ResizeShorter`, `resize=None`), every image is padded right and bottom to the largest height and width in
the batch, rounded up to the mode's `stride`, with the mode's `pad_value`. `meta.batch_pad` records that part.
An empty list gives `(0, C, H, W)` for fixed-size modes and `ValueError` for variable-size modes.

`out=`: a C-contiguous array of the exact output shape and dtype, else `ValueError`. Input images: `uint8`,
`uint16` or `float32`, any strides (non-contiguous input is copied with a debug log, as the dtype policy says).
NaN/inf in float images: `ValueError`. Zero-size images: `ValueError`.

### Metadata

`BatchMeta` holds per-image `ImageMeta`; `meta[i]` returns one, `len(meta)` is the batch size. `ImageMeta` fields
(all in pixels, `(h, w)` or `(x, y)` order as named):

- `orig_shape (h, w)`, `resized_shape (h, w)` (after resize, before crop/pad: the valid region is this minus crop),
  `scale (sx, sy)` = actual `new / orig` per axis after rounding, `crop (x, y)` offset in resized coordinates
  (`ResizeCrop`; else 0), `pad (left, top, right, bottom)` total including batch padding, `batch_pad (right, bottom)`,
  `output_shape (h, w)`.
- `to_original(boxes, *, clip=False)`: `x_orig = (x - pad_left + crop_x) / sx`, same for y. `to_input(boxes)`: the
  inverse. HBB `(N, 4)` and OBB `(N, 4, 2)`; other shapes `ValueError`. `clip=True` clips HBB to `orig_shape`; with
  OBB it raises `NotImplementedError`. Computed in the boxes' dtype (dtype policy); a new array is returned.
- `BatchMeta.to_original(boxes, *, image_index=None, clip=False)` and `to_input`: `image_index` is an int array `(N,)`;
  it may be omitted only for a batch of one. Out-of-range index: `ValueError`.
- `to_dict()` / `from_dict()` on both, JSON-compatible (plain ints and floats), round-trip exact.

`Preprocessor.to_dict()` / `from_dict()` hold the configuration (orders, normalize, resize, layout, dtype, quantize);
`interpolation` is stored as its integer flag.

## Implementation shape

- Python: `python/fastpipo/_preprocess.py` (`Preprocessor`, resize modes, `Normalize`, `Quantize`), `_meta.py`
  (`ImageMeta`, `BatchMeta`). Exported from `fastpipo/__init__.py`.
- C++: `include/fastpipo/preprocess/pack.hpp`, a template over input type (`uint8`, `uint16`, `float`) and output type
  (`float`, `uint16` bits for float16, `uint8`, `int8`): copy a resized HWC image into a region of the output with
  channel selection (order and alpha drop, or gray replication), per-channel `(x / divisor - mean) / std`, optional
  quantize, and fill the pad with the normalized pad value; NCHW or NHWC. Float results must equal the NumPy reference
  bit for bit (same float32 operation order; a 256-entry table per channel for `uint8` is fine if it holds the same
  values). Binding `_core.pack(...)` in `src/bindings/module.cpp`, GIL released.
- Geometry (sizes, pads, crop, scale) is computed in Python and passed to the kernel.

## Tests

- Kernel and `Preprocessor` output bit-exact against a NumPy reference in the test suite (cv2.resize, then crop, pad,
  channel order, float32 formula, cast), over every mode, preset, dtype, layout, order pair, gray, RGBA, odd sizes,
  1×1 images, batches of mixed sizes, `out=`.
- Golden float output against the frameworks, bit-exact: torchvision `ToTensor` + `Normalize` (imagenet, clip,
  signed) on the same cv2-resized uint8 image, Ultralytics `/ 255` (unit, from a real `LetterBox` run), and torch
  float32 `(x - mean) / std` as Detectron2 computes it (imagenet_255, caffe). Skipped when torch, torchvision or
  ultralytics are absent (they are benchmark requirements, not test requirements).
- `ResizeShorter` sizes against the Detectron2 rule above on many shapes around `.5` boundaries and `max_size`.
- Geometry: Ultralytics `LetterBox` (square and `auto`, center and not, scaleup and not): resized size, pads and the
  padded uint8 image equal FastPiPo's with `normalize="none"`, `dtype="uint8"`. torchvision `Resize(short)` +
  `CenterCrop`: size and offsets equal. Ultralytics and torchvision are test-only (benchmark requirements; skipped
  if absent).
- `to_original(to_input(b)) ≈ b` property tests; validation errors listed above; C++ Catch2 test for the kernel with
  ASan/UBSan as today.

## Benchmarks

No speed gate. `benchmarks/results/v0.7/`: kernel (`_core.pack` vs the NumPy chain) and full preprocess (FastPiPo vs
the NumPy chain, `cv2.dnn.blobFromImage` where it can express the same thing, torchvision transforms) at 640 letterbox,
1333/800 resize-shorter and 256/224 resize-crop, uint8 HD and 4K input, batch 1 and 8; median and p95 with machine
specs. Report as measured, including where FastPiPo is not faster.

## Docs and records

- `docs/decisions.md` rows: v0.7 scope widened to preprocessing for every model family; cv2 optional (Python only);
  required channel orders; presets bind values only; batch padding; next version = classification and mask
  post-processing, upstream work moves one version later (my call on numbering: v0.8 post-processing, v0.9 upstream).
- `.kiro/steering/product.md` (scope, roadmap, "Not in v1" now excludes classification post-processing only until
  its version), `structure.md` (new files), `README.md` roadmap and a preprocessing section, `docs/semantics.md`
  (geometry rules), `docs/architecture.md`, `CHANGELOG.md` 0.7.0, version 0.7.0.

## Left to the builder

File split inside `_preprocess.py`, kernel loop structure, whether to use a lookup table, error message wording,
`__repr__`, benchmark script names, test file names (following `tests/python/test_*_cases.py` / `golden/`).
