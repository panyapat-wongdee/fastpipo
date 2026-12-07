# Design: v0.12 — nearest mask resizing, cheaper crop output, `outside=` for `ResizeCrop`, public pairwise IoU/IoS

## Intent

The roadmap to 1.0 (decision log, 6 Dec 2026, "Roadmap to 1.0") gives v0.12 the mask work left over from v0.8 and a
public pairwise overlap function. Each part closes a gap that is already written down:

- `docs/semantics.md` says Mask2Former instance masks use `nearest` in transformers, "which FastPiPo does not
  implement". supervision resizes masks with `cv2.INTER_NEAREST` (`CompactMask` resizing, the mask conversion in
  `detection/utils/internal.py`).
- `benchmarks/results/v0.8/README.md` says `output="crop"` is not faster than dense: `resize_masks(output="crop")`
  decodes every mask over the whole image in chunks and then cuts crops (`_decode.py`, `_CHUNK_PIXELS`).
- The 6 Dec 2026 row "`ResizeCrop` meta is not accepted by the mask decoders" says an `outside=` fill can be added
  later without breaking the API.
- The core has overlap kernels that match supervision (HBB `metric_sv`, the oriented metric, pixel counts on crops),
  but users can only reach them through NMS and merging. Users who match detections to tracks or predictions to
  ground truth need the `(N, M)` matrix itself.

Nothing is released in v0.12 (the release of 0.3.0 and later waits until after v0.16, decision log 7 Dec 2026). The
version becomes 0.12.0 with the heading `## 0.12.0 - unreleased`.

## Decisions taken in the conversation (7 Dec 2026)

- **Pairwise overlap follows supervision 0.32.3** on HBB, OBB and masks, IoU and IoS, and returns the full
  `(N, M)` matrix. Rejected: torchvision `box_iou` rounding (no kernel in the core, and the rounding differs from
  supervision); a `semantics=` switch (twice the API and tests; it can be added later without a break).
- **Three resize modes:** `"bilinear"` (default, torch, unchanged), `"nearest"` (torch `F.interpolate(mode="nearest")`)
  and `"nearest_cv2"` (`cv2.resize(..., INTER_NEAREST)`). The parameter is called **`mode=`** (torch's name) and not
  `interpolation=`, because `interpolation=` on `Resize` / `Letterbox` / ... means a cv2 flag and the decoders follow
  torch. Measured on 31,243 size pairs (source 1–199, target 1–1,093 px): torch and cv2 nearest pick a different
  source index in 2,142 (6.9%), for example 2 → 218 px differs at one pixel.
- **`outside=` is a constant fill.** Default `None` keeps today's `ValueError`. Rejected: extrapolating from the
  visible part (it invents data and has no reference).
- **Approach A:** every new computation runs in the C++ core; Python validates and dispatches (below).
- No ready-made Mask2Former chain: users call `resize_masks` twice (bilinear to 384, then nearest).

## Approaches considered

- **A. Everything in the C++ core (chosen).** Nearest index maps, the crop windows, the `outside=` fill and the
  cross-set pixel counts are C++; HBB and OBB overlap reuse the existing kernels. Keeps the decoders' rule of never
  building a full-size float intermediate, and keeps one code path per mode.
- **B. NumPy in Python** (fancy indexing for nearest, broadcasting for IoU). Rejected: `(N, H, W)` working sets, the
  rounding order of supervision is harder to pin, and it would not be faster than the references.
- **C. Mixed** (C++ for IoU and windows, NumPy for nearest). Rejected: `"nearest"` would not get the crop window, and
  `semantic_masks` would have two chains.

## Goals

Section letters are used by the plan.

### A. Resize modes for the decoders

1. `resize_masks(..., mode="bilinear")` and `semantic_masks(..., mode="bilinear")` gain `mode=` with
   `"bilinear" | "nearest" | "nearest_cv2"` (new `Literal` `_types.ResizeMode`). An unknown value raises
   `ValueError` through `check_option`. `"bilinear"` output is unchanged bit for bit (existing goldens).
2. The mode applies to every resize in the chain: `chain="two_step"` resizes map → `output_shape` and valid region →
   `orig_shape` with the same mode; `chain="direct"` resizes once. A resize to the same size is skipped, as today.
3. Index rules, to be confirmed by probes against the installed references before coding (agent's call: record the
   probed formula in `semantics.md`):
   - `"nearest"`: torch CPU, float32 scale `in / out`, source `min(floor(dst * scale), in - 1)`, including torch's
     special cases if the probe shows any.
   - `"nearest_cv2"`: OpenCV 5.1.0.95 (the pinned version), double scale, source `min(floor(dst * (in / out)), in - 1)`
     or whatever the probe shows.
   Nearest only selects pixels, so `value > threshold` and argmax commute with it: the nearest results must equal the
   reference with **no** ambiguous pixels (unlike bilinear, where `semantics.md` allows a `1e-5` band).
4. `masks_from_prototypes` and `paste_masks` keep their fixed rules (Ultralytics and torchvision are bilinear); no
   `mode=` there.

### B. `resize_masks(output="crop")` computes only a window per mask

1. For each mask, find a conservative rectangle in `orig_shape` outside which `value > threshold` cannot hold, and
   decode only that rectangle (through `decode_threshold`'s existing `bounds` argument or an equivalent C++ path).
2. **Conservative under float rounding.** For bilinear, four neighbours that are all `<= threshold` do not prove the
   output is `<= threshold`: the weighted sum can round up by an ulp. A source pixel counts as active when
   `value > threshold - margin`, where `margin` bounds the rounding of the kernel (a few ulps of the largest absolute
   value involved); the builder derives it from the kernel formula in `semantics.md` and writes the argument in a
   comment next to the code. In `two_step` the bound is carried through both resizes. For nearest, the window is
   exact (the active source pixels mapped through the index map).
3. **Same output as today:** the returned `CropMasks` equals today's `output="crop"` result field for field (`data`,
   `indptr`, `offsets`, `shapes`, `image_shape`), so windows are tightened to the set pixels, and a mask with no set
   pixel has the same empty crop as today.
4. Applies to all three modes and to `outside=` (section C). `output="dense"` is unchanged.
5. Expected effect: the cost follows the mask area instead of `N × H × W`. Measured in section E; no target number.

### C. `outside=` for `ResizeCrop` meta

1. `resize_masks`, `masks_from_prototypes` and `semantic_masks` gain `outside=None`. With `None`, a meta with
   `crop != (0, 0)` raises today's `ValueError`, whose message now also names `outside=`.
2. Accepted values: `bool` for `resize_masks`, `masks_from_prototypes` and single-channel `semantic_masks`; `int` in
   the int32 range for multi-class `semantic_masks` (a label, for example an ignore index 255 or -1). Agent's call,
   following the project's rule for boolean options: the bool form accepts `bool` and `np.bool_` only, and the label
   form accepts Python and NumPy integers but not `bool` / `np.bool_` or floats; a wrong type raises `TypeError`, a
   label outside int32 raises `ValueError`. `outside=` with a meta whose crop is `(0, 0)` is accepted and has no
   effect (agent's call: one call works for every preset).
3. **Rule (FastPiPo's own; there is no reference).** The visible part of the original image is the rectangle that the
   crop window maps to through the meta: `meta.to_original` of the box `(0, 0, out_w, out_h)` in model-input pixels
   (minus padding), rounded to integer pixels and clipped to `orig_shape`. The builder fixes the rounding (agent's
   suggestion: round each edge to the nearest integer, ties as `np.rint`) and documents it in `semantics.md`. Inside
   that rectangle the map is decoded as if the visible part were the whole image, resized to the rectangle's size with
   the chosen `mode`; outside it every pixel is `outside`.
4. `chain="direct"` with a crop raises `ValueError` (Hugging Face has no crop rule either; agent's call).
5. `masks_from_prototypes`: the boxes stay in original-image pixels, as today (no API change). Agent's call: the fill
   stays inside each box, because `process_mask_native` keeps pixels only inside the box. So a pixel inside the box
   and outside the visible rectangle is `outside`, a pixel inside the box and inside the rectangle follows
   `process_mask_native` on the visible part, and a pixel outside the box is `False`. (`resize_masks` has no boxes, so
   there the fill covers the whole cut-off part.) If this conflicts with the letterbox check (`_proto_plan`), the
   builder stops and reports instead of relaxing the check.

### D. Public pairwise overlap

1. `fpp.box_iou(a, b, *, metric="iou", out=None) -> np.ndarray` dispatched on shape: `(N, 4)` with `(M, 4)` is HBB
   xyxy, `(N, 4, 2)` with `(M, 4, 2)` is OBB corners. Mixed shapes, `(N, 8)` and other shapes raise `ValueError`
   (the message suggests `reshape(-1, 4, 2)` for `(N, 8)`). `metric` is `_types.Metric` (`"iou" | "ios"`).
2. `fpp.mask_iou(a, b, *, metric="iou", out=None) -> np.ndarray` on dense `(N, H, W)` bool or `fpp.CropMasks`, in any
   combination; both must have the same image shape (`ValueError` otherwise). uint8 masks raise `ValueError` as in
   the rest of the mask API (decision log 6 Dec 2026).
3. Values and dtypes equal supervision 0.32.3 bit for bit:
   - HBB: `sv.box_iou_batch` (float64 arithmetic, result float32). Boxes of any real dtype go to float64 in the core
     (agent's call: supervision upcasts to float64 itself, so this is exact; it differs from the float32 policy of the
     merge functions on purpose). Integer coordinates beyond 2**53 raise `ValueError` (supervision has a special path
     there; FastPiPo does not reproduce it).
   - OBB: `sv.oriented_box_iou_batch` (float64), including the `a is b` case where supervision computes the upper
     triangle and mirrors it (`semantics.md`, "subject" and "clip" order).
   - Masks: `sv.mask_iou_batch` (dense) and `compact_mask_iou_batch` (`CompactMask`): counts in float32 up to
     2**24 image pixels, float64 above; the result dtype follows supervision (float64), confirmed by probe.
   - Inverted boxes keep the documented difference (`semantics.md`: areas clamped at 0); the goldens exclude them.
4. NaN or inf in boxes raise `ValueError`. N = 0 or M = 0 returns an empty `(N, M)` array of the result dtype.
   `out=` must have shape `(N, M)` and the result dtype, C-contiguous, no overlap with the inputs; otherwise
   `ValueError`. The GIL is released during the computation.
5. Mask overlap uses the crops (bounding-box test, then pixel counts, as `mask_pair_overlaps` does within one set);
   a cross-set variant is added in C++.
6. Both functions are in `__all__`, typed, and listed in the README API section.

### E. Benchmarks, docs and version

1. `benchmarks/results/v0.12/README.md` with kernel and full-call rows (median and p95, machine, versions, threads):
   `box_iou` vs `sv.box_iou_batch` and `sv.oriented_box_iou_batch` (N = M = 1,000 and 5,000), `mask_iou` vs
   `sv.mask_iou_batch` dense and `CompactMask` (1080p, 100 and 500 masks), `resize_masks` crop vs dense and vs the
   v0.8 crop timing, nearest vs torch and cv2. Single-machine numbers are labeled as not final.
2. `docs/semantics.md`: the nearest rules, the window margin argument, the `outside=` rule, the pairwise functions.
   Remove the sentence that FastPiPo does not implement nearest.
3. Decision-log rows for the decisions above; CHANGELOG `## 0.12.0 - unreleased`; version 0.12.0 in `pyproject.toml`,
   CMake and `_core.version()`; steering files (`product.md` roadmap status, `structure.md` if files are added).

## Tests

- Goldens: `box_iou` vs supervision (HBB float32 and float64 input, IoU and IoS, random and edge boxes, `a is b`),
  OBB the same; `mask_iou` vs dense and `CompactMask` supervision. These run in CI (supervision is installed there).
- Nearest vs cv2 `INTER_NEAREST` (CI) and vs torch `F.interpolate` (golden-ml, skipped without torch), over many
  size pairs including the 2 → 218 case, for `resize_masks` and `semantic_masks` in both chains, exact equality.
- A Mask2Former instance chain against transformers' `post_process_instance_segmentation(return_binary_maps=True)`
  with two `resize_masks` calls (golden-ml, local before a release).
- Crop window: `output="crop"` equals today's crop result (computed through dense) for all modes, including maps
  with many values equal to the threshold or one ulp below, negative thresholds, masks touching the border, empty
  masks, and full-image masks.
- `outside=`: hand-computed cases for each preset with a crop, both value types, `None` still raising, direct chain
  raising, crop `(0, 0)` unchanged.
- Validation: shapes, dtypes, NaN, `out=`, empty inputs, mixed dense/`CropMasks`.

## Non-goals

- GIoU / DIoU / CIoU, a sparse (thresholded) overlap output, torchvision rounding.
- `mode=` on `masks_from_prototypes` and `paste_masks`; `nearest-exact` or other torch / cv2 modes.
- A one-call Mask2Former decoder.
- Faster `masks_from_prototypes(output="crop")` (only `resize_masks` is in the roadmap).

## Anti-goals

- Any change to existing outputs (bilinear decoders, merges, goldens) or to existing defaults.
- A crop window that can drop a pixel the dense path sets, even in rare float cases.
- An `outside=` default that fills silently.

## Constraints

- No golden or bit-exact value changes; the new parameters are keyword-only with defaults that keep today's behavior.
- Runtime dependency stays `numpy>=1.26`; cv2, torch and supervision are test references only (cv2 stays lazy in the
  package and is not needed by `"nearest_cv2"`, which is reimplemented in C++).
- No Python or nanobind headers in `include/` or `src/core/`; C++17; `-ffp-contract=off` and `/fp:precise` stay.
- Every platform in CI (Linux x86_64 and ARM, macOS arm64, Windows) runs the new tests.

## Left to the builder

- File layout in the core (new header for index maps or extend `masks.cpp`), binding names, and the plan's task split.
- The exact margin formula of B.2 and the rounding of C.3, documented as stated.
- Benchmark script structure (extend `bench_masks.py` or add a script).
