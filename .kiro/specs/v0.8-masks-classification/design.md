# Design: v0.8 — classification, semantic and instance mask post-processing

## Intent

v0.7 added `fpp.Preprocessor` so FastPiPo covers preprocessing for classifiers, detectors and segmentation models.
The goal set on 5 Dec 2026 is "one library that does pre- and post-processing completely, for every model, and is easy
to use". v0.8 closes the post-processing side for the model families that v0.7 prepares input for:

- **Classifiers:** softmax / sigmoid, top-k, multi-label threshold.
- **Semantic segmentation:** class maps in the original image, from logits and the v0.7 `meta`.
- **Instance segmentation** (developer choice "ข", 6 Dec 2026, reversing the 2 Dec 2026 row "Instance masks stay out
  of v1"): decode masks from the common model output forms, and NMS / merging on masks, including tiled inference.
  The developer has no specific model in mind and wants FastPiPo to cover instance masks in general.

The instance-mask merge is the part closest to FastPiPo's original selling point (array-native merging for tiled
detection): supervision's mask NMS / NMM is slow Python and NumPy, and FastPiPo's supervision adapter delegates
masks to it today.

Speed is a by-product, as in v0.7. Correctness before speed. Nothing silent: no guessed activation or threshold.

## Decisions taken in the conversation (6 Dec 2026)

- Scope = classification + semantic + instance decoding + instance merging, in one version, built and reviewed in
  that order.
- **Mask storage (option "ค", developer):** both dense `(N, H, W)` bool arrays and a box-local crop container
  (`fpp.CropMasks`) are accepted; **the output uses the same form as the input**.
- **Reference for instance-mask semantics: supervision 0.32.3** (developer approval). supervision works on pixels, so
  bit-exact tests are possible, its grouping uses mask overlap, and it merges masks by OR. SAHI stores masks as
  polygons and merges them with shapely / GEOS (`buffer(0)`, `union`), then rasterizes with `round` + `cv2.fillPoly`;
  measured with SAHI 0.14.1 on a 40×40 image: two solid squares equal `a | b`, a mask with a hole gets the hole filled
  (25 extra pixels), a 1-pixel line is dropped already when the prediction is built (25 missing pixels). Reproducing
  that needs GEOS behavior and is not worth it.
- **SAHI users keep SAHI's exact output:** the drop-in `Fast*Postprocess` classes group with FastPiPo (SAHI groups by
  box overlap, which FastPiPo already matches bit for bit) and call SAHI's own `get_merged_mask` in SAHI's order.
  Only the grouping gets faster.

## Goals

- `fpp.classify`, `fpp.semantic_masks`.
- `fpp.CropMasks`, conversions to and from dense masks and supervision's `CompactMask`.
- Instance decoders: `fpp.masks_from_prototypes` (YOLO-seg), `fpp.paste_masks` (Mask R-CNN), `fpp.resize_masks`
  (dense per-instance logits: SAM, Mask2Former / DETR-style).
- `masks=` on `fpp.nms`, `fpp.greedy_nmm`, `fpp.soft_nms` and `fpp.merge_tiles`, with supervision 0.32.3 semantics.
- supervision adapter (`with_nms`, `with_nmm`, `with_soft_nms`) handles dense and `CompactMask` masks natively.
- SAHI drop-in classes handle predictions with masks (grouping by FastPiPo, mask union by SAHI).
- Golden, property and C++ tests; benchmarks; docs; version 0.8.0.

## Non-goals

- Keypoints / pose, panoptic fusion (combining instance and semantic output), polygons or COCO RLE output.
- Mask2Former's instance score (class probability × mean mask probability) and query-class matching: the user
  computes scores; FastPiPo maps masks.
- Ultralytics' input-resolution masks (the non-`retina_masks` default) and `process_mask_local`; FastPiPo returns
  masks in the original image.
- GPU tensors (`TypeError`, as in v0.7), half-precision mask arithmetic.
- `fpp.nmm` (SAHI NMM) and weighted box fusion on masks (no reference).
- Re-implementing SAHI's polygon merge.

## Anti-goals

- Copying Ultralytics code (AGPL-3.0). Its decode rules are written below in our own words; Ultralytics is run in
  tests only (as in v0.7).
- A default threshold or activation that the user did not choose.
- Linking OpenCV or torch into C++; new runtime dependencies (runtime stays `numpy>=1.26`).
- Materializing `(N, H, W)` or `(C, H, W)` float intermediates at the original size when the output does not need
  them (a 4K image with 150 classes is 5 GB of float32).

## Constraints

- C++17, nanobind, no NumPy C API, no Python headers in `include/` or `src/core/` (`tech.md`, `structure.md`).
- NumPy 1.26 and 2.x, Python 3.10+, x86-64 and aarch64 (CI as today). Reference versions: supervision 0.32.3,
  SAHI 0.14.1, torchvision 0.26.0, ultralytics 8.4.222 (benchmark requirements; tests skip when absent).
- Tests may need `torch` for the bilinear reference; it is a benchmark requirement, so those tests skip without it.
  CI does not install torch, torchvision, ultralytics or transformers (developer decision, 6 Dec 2026, as in v0.7):
  their golden tests run locally before release; the NumPy bilinear reference (Tests) covers the kernel's bits in CI.

## Approaches considered

**Mask storage.**

1. Dense `(N, H, W)` only: simplest, but 1,000 objects on a 4K image is about 8 GB, which rules out the dense tiled
   scenes FastPiPo targets.
2. Box-local crops only (flat arrays + CSR): low memory, overlap computed only where crops meet; one new type.
3. **Both, output follows input (chosen by the developer).**

**Instance-mask reference.**

1. SAHI: polygon union through GEOS; not reproducible bit for bit and changes mask shape (holes, thin parts).
2. **supervision 0.32.3 (chosen):** pixel semantics, mask-overlap grouping, OR merge; slow Python reference.

**Resize kernel for decoding.** cv2 `INTER_LINEAR` is never bitwise equal to torch `F.interpolate(bilinear,
align_corners=False)` (max differences 1e-6 to 6e-4; up to 13 flipped pixels per 1.67M after thresholding), and every
reference here uses torch. A small C++ bilinear kernel that follows torch's float32 CPU formula reproduced Ultralytics'
masks on 126M pixels with 0 differences. **Chosen: own C++ bilinear kernel (no cv2 in decoding).**

## Public API

### Classification

```python
res = fpp.classify(logits, *, activation, top_k=5)
res.probs            # (B, K) or (K,): scores after the activation, input dtype
res.indices          # (B, k) or (k,) int64, by score descending; ties by ascending class index
res.scores           # (B, k) or (k,)
res.above(threshold) # multi-label: Groups-like CSR (indptr (B+1,), indices, scores), each row by score descending
```

- `logits`: `(K,)` or `(B, K)`, float32 or float64 (others converted to float32, debug log, as the dtype policy says).
  NaN/inf: `ValueError`. `K = 0`: `ValueError`.
- `activation` is required, keyword-only: `"softmax"`, `"sigmoid"` or `"none"` (input is already scores, e.g.
  Ultralytics classifiers return softmax).
- Softmax: `e = exp(x - max(x)); p = e / sum(e)` per row, in the input dtype. Sigmoid: `1 / (1 + exp(-x))`.
  Implemented in NumPy (my call: no kernel is worth it here). Equal to torch within 1e-6 relative, not bit for bit.
- `top_k ≥ 1`; values above `K` give `K` (my call). Ties: stable, ascending class index (`np.argsort(-p,
  kind="stable")` semantics). torch `topk` and Ultralytics `top5` have unspecified tie order; tests compare on
  distinct scores.
- `above(threshold)`: classes with `p >= threshold` (my call: `>=`), threshold finite.

### Mask containers

- **Dense:** `np.ndarray` `(N, H, W)` of `bool`. Other dtypes raise `ValueError` asking for `.astype(bool)` (my call:
  supervision silently computes wrong IoU for uint8 masks holding 255).
- **`fpp.CropMasks`** (frozen):
  - `data` `(M,)` bool, the crops concatenated, each row-major; `indptr` `(N + 1,)` int64;
  - `offsets` `(N, 2)` int32, `(x, y)` of each crop's top-left pixel in the image;
  - `shapes` `(N, 2)` int32, `(h, w)` of each crop; `image_shape` `(H, W)`.
  - Invariant: every crop lies inside the image (`0 <= x`, `x + w <= W`, same for y); `h` or `w` may be 0 (empty
    mask). Construction validates it (`ValueError`).
  - `CropMasks.from_dense(masks)`: each crop is the tight bounding box of the mask's pixels (lossless).
  - `to_dense()`, `crop(i)` (a view, `(h, w)`), `select(indices)`, `area()` (int64), `len()`.
- **supervision `CompactMask`:** `fastpipo.supervision.from_compact_mask(cm) -> CropMasks` (crop and offset taken as
  stored, no re-tightening) and `to_compact_mask(crop_masks) -> CompactMask` (lossless, same crops). Lazy import of
  supervision, as for the other adapters.

### Mapping to the original image (shared rule)

Decoders take the v0.7 `ImageMeta` (or a one-image `BatchMeta`). Supported resize modes: `Resize`, `Letterbox`,
`ResizeShorter`, `NoResize` / `resize=None`. **`ResizeCrop` raises `ValueError`**: the crop drops part of the
original image, so a mask cannot cover the whole original; filling the unseen border would look like a model
decision (developer confirmed 6 Dec 2026; an explicit `outside=` fill can be added later without breaking the API).
`paste_masks` does not take `meta` and is not affected; `meta.to_original(boxes)` keeps working.

All resizing uses FastPiPo's bilinear kernel, defined as torch `F.interpolate(mode="bilinear", align_corners=False,
antialias=False)` on float32 (CPU): for output index `j`, `s = f32(in) / f32(out)`, `src = max(fma(s, j + 0.5, -0.5),
0)`, `i0 = min(floor(src), in - 1)`, `i1 = min(i0 + 1, in - 1)`, `l1 = src - i0`, `l0 = 1 - l1`; value
`fma(h0, fma(w0, a, w1 * b), h1 * fma(w0, c, w1 * d))` (columns first, then rows). float64 input is converted to
float32 for resizing (the references run in float32).
Measured against torch 2.11 CPU (Task 3, 6 Dec 2026): the kernel is bit-identical to `F.interpolate` on every upscale
from inputs of 28 pixels or more, on 640×480 → 333×250 and on width-only resizing. It differs on tiny inputs (1→5, 2→3,
3→2), on height-only shrinks and on strong shrinks (137→28), by at most 2 ulp of the input magnitude, because torch uses
another rounding order on those paths. The golden test pins both facts; thresholded masks differ only when a logit lies
within about 1e-7 of the threshold.

### Semantic segmentation

```python
labels = fpp.semantic_masks(logits, meta, *, threshold=None, chain="two_step")
```

`chain` (my call after the builder check, also on `resize_masks`): `"two_step"` (default) is the pipeline below, the
mmseg / SAM order; `"direct"` resizes the logits once, straight from `(h, w)` to `orig_shape`, with the padding cut
done at logit resolution by sampling only the valid region, the Hugging Face `post_process_semantic_segmentation` /
`post_process_instance_segmentation` order (SegFormer, Mask2Former, DETR). The two give different pixels, so the user
picks the one their model's own post-processing uses. `"direct"` with non-zero padding: the builder confirms against
transformers how (or whether) it removes padding, and records the rule in `docs/semantics.md`; if transformers has no
padding rule, `"direct"` with padding raises `ValueError`. transformers (Apache-2.0) is added to the benchmark
requirements for the golden tests.

- `logits`: `(C, h, w)` for one image or `(B, C, h, w)` with `len(meta) == B`. `(h, w)` may be any size; the model
  input size is `meta.output_shape`.
- Pipeline per image with `chain="two_step"` (the mmseg / SAM order, "resize the logits, then argmax"):
  1. upsample bilinear to the model input size `output_shape` (skipped when equal);
  2. cut the valid region `[pad_top : pad_top + resized_h, pad_left : pad_left + resized_w]` (batch padding included in
     `pad`);
  3. resize bilinear to `orig_shape`;
  4. `C ≥ 2`: argmax over classes, first maximum on ties → `int32` `(H, W)`. `C == 1`: `threshold` is required and
     the output is `bool` `value > threshold` (the value is whatever the model gave: logits → threshold 0, probabilities
     → e.g. 0.5); `threshold` with `C ≥ 2` raises `ValueError`.
- The kernel computes steps 1–4 per output pixel without storing the intermediate float maps at the original size
  (left to the builder how; the result must equal the step-by-step reference).
- Returns one array for `(C, h, w)` input, a list of arrays for `(B, C, h, w)` (sizes differ per image).

**`chain="direct"` rule (verified on transformers 5.26.0, Task 4).** SegFormer `post_process_semantic_segmentation` and
Mask2Former `post_process_semantic_segmentation` call `F.interpolate(logits, size=target_size, mode="bilinear",
align_corners=False)` once and have no padding rule. Mask2Former `post_process_instance_segmentation` resizes the
instance masks with `mode="nearest"`, which FastPiPo does not implement, so `resize_masks(chain="direct")` follows the
bilinear semantic order only. Hence `chain="direct"` resizes the `(h, w)` maps straight to `orig_shape` and raises
`ValueError` when `meta.pad` or `meta.batch_pad` is non-zero. A one-channel threshold compares in float32.

### Instance decoders

All return masks in the original image of one `ImageMeta`. `output="dense"` (default, my call: familiar) gives
`(N, H, W)` bool; `output="crop"` gives `CropMasks`, computed only inside the region that can be non-zero, and equal to
`CropMasks.from_dense` of the dense result. No instance is dropped (Ultralytics drops empty masks in `predict`;
FastPiPo leaves filtering to the user). `N = 0` gives an empty result of the requested form.

**`fpp.masks_from_prototypes(protos, coefficients, boxes, meta, *, output="dense")`** — YOLO-seg. Reference:
Ultralytics 8.4.222 `process_mask_native` (the `retina_masks=True` path). My call after the builder check: the
function, not what `predict()` returns. `predict()` switches to `process_mask_local` when `N·H·W > 2**22` (CPU) or
`2**25` (GPU), about three detections on a 1080p image on CPU, and that path differs by a few pixels (3 of 2.1M
foreground pixels on 20 random masks at 1920×1080; 12,793 pixels in one 96×160 → 333×517 case). One rule that does not
depend on N or the device is easier to trust; the docs state the difference.

- `protos` `(P, mh, mw)` float32 (or float16, converted), `coefficients` `(N, P)`, `boxes` `(N, 4)` xyxy **in the
  original image** (after `meta.to_original`).
- The stride `s = output_h / mh` must equal `output_w / mw` and be an integer (else `ValueError`).
- Rule: logits = `coefficients @ protos` (float32). Let `pad_h, pad_w` be the total padding (top + bottom, left +
  right, from `meta`), `pad = pad_h | pad_w`. Upsample factor `f = s // gcd(s, pad | (pad // 2))`, the smallest
  factor that puts the padding cut on whole pixels (Ultralytics `ops.py:682-684` hard-codes `s = 4`; FastPiPo uses the
  measured `s` and equals it for `s = 4`). If `f > 1`, upsample the logits bilinear by `f` (torch's `scale_factor`
  path; for integer `f` its source scale `1/f` equals `in/out`). Cut the valid region of `meta` at that resolution
  (left/top pad divided by `s / f`; Ultralytics derives the same cut from the shapes with `letterbox_span`, equal when
  the letterbox is Ultralytics' geometry, which v0.7 checks), resize bilinear to `orig_shape`, threshold `> 0`, then
  keep pixel `(r, c)` only where `x1 <= c < x2` and `y1 <= r < y2` (float box compared with integer indices). If a
  padding cut is still not whole at resolution `f` (possible only with non-Ultralytics geometry), raise `ValueError`.
- With `output="crop"` only the box region is computed.

**`fpp.paste_masks(masks, boxes, image_shape, *, threshold, output="dense")`** — Mask R-CNN. Reference: torchvision
0.26.0 `paste_masks_in_image(padding=1)` followed by `> threshold`.

- `masks` `(N, M, M)` or `(N, 1, M, M)` (square only), the values the model gives (torchvision: probabilities after
  sigmoid, so `threshold=0.5`); `threshold` is required. `boxes` `(N, 4)` in the original image; `image_shape (H, W)`.
- Rule: pad the map with one zero pixel per side; scale the box around its centre by `(M + 2) / M` (float32), convert
  to int64 by truncation toward zero; size `w = max(x2 - x1 + 1, 1)`, same for h; resize the padded map bilinear to
  `(h, w)`; paste the part inside the image at `[max(y1, 0) : min(y2 + 1, H), max(x1, 0) : min(x2 + 1, W)]`.
- A box entirely outside the image gives an empty mask (torchvision raises `RuntimeError`; documented difference).

**`fpp.resize_masks(masks, meta, *, threshold, chain="two_step", output="dense")`** — dense per-instance maps
`(N, h, w)` (SAM, Mask2Former, DETR-style). Same resize as `semantic_masks` (`chain` included) per instance, then
`value > threshold` (`threshold` required). References: the torch `F.interpolate` chain of SAM's `postprocess_masks`
(`"two_step"`), transformers' Mask2Former / DETR post-processing resize (`"direct"`).

### NMS and merging on masks

New keyword `masks=` (dense or `CropMasks`, `N` rows, all with the same image shape) on:

- `fpp.nms(boxes, scores, class_ids, *, masks=...)` = supervision `mask_non_max_suppression`;
- `fpp.greedy_nmm(..., masks=...)` = supervision `mask_non_max_merge` + `Detections.with_nmm` merging;
- `fpp.soft_nms(..., masks=...)` = supervision `mask_soft_non_max_suppression` (Gaussian; IoU or IoS, the
  function's `overlap_metric`);
- `fpp.merge_tiles(..., masks=..., image_shape=(H, W))`, methods `"nms"`, `"greedy_nmm"`, `"soft_nms"`.

Rules (from supervision 0.32.3, read and verified; full text goes into `docs/semantics.md`):

- `semantics=None` selects `"supervision"` when `masks` is given; `"sahi"` (or `"ensemble_boxes"`) with masks raises
  `ValueError` naming the SAHI drop-in classes. `nmm` and the fusion functions have no `masks=`.
- `boxes` stay required: they give the class buckets' tie rule, the merged boxes and the score weights; overlap is
  computed on masks only.
- Overlap: per pair, `inter` = common pixels; with `P = H * W`, counts are float32 if `P <= 2**24`, else float64;
  IoU = `inter / ((area_a + area_b) - inter)`, IoS = `inter / min(area_a, area_b)`, in that dtype; a zero denominator
  gives 0; compared as float64 with the threshold.
- NMS: score descending, suppress `j` when overlap `> thr` and same class. Returns kept input indices, ascending (the
  current supervision-mode order).
- NMM: **transitive**: the leader's candidate mask is the OR of the group so far; repeat until no remaining mask has
  overlap `>= thr` and `> 0` with it; per class in ascending class order. Merged row: box = envelope of member boxes;
  score = `float32(sum(area_box * score) / sum(area_box))` with box areas (no +1), the winner's score when the area sum
  is `<= 0`; class / data from the first maximum score; mask = OR of members; singletons unchanged. Result:
  `MergeResult` with a new field `masks` (dense or `CropMasks`, as the input; None without masks).
- soft-NMS: `decayed_j = s_j * exp(-(Σ_{i before j, same class} iou_ij²) / sigma)` from the original sorted scores,
  one pass. Masks are not changed by soft-NMS. `SoftNmsResult` gains a field `masks` (my call after the builder
  check), None without masks: from `fpp.soft_nms` the input masks of the `keep` rows in `keep` order, from
  `merge_tiles` the same rows moved to the full image, so a caller does not move the tile masks a second time.
- **Tie order:** FastPiPo's tie rule (score descending, then the box x1, y1, x2, y2, then input index), as for every
  supervision-mode function (supervision's `argsort` is unstable). Golden tests use distinct scores.
- Only pairs whose tight mask bounding boxes overlap are counted (exact: non-overlapping pairs have overlap 0, which
  never suppresses or merges). The candidate pairs come from the existing grid on those boxes.
- `merge_tiles` with masks: `masks` is a list of `T` per-tile entries (dense `(n_t, h_t, w_t)` bool or `CropMasks`
  with `image_shape` = tile size), all the same form. Masks are moved like supervision's `move_masks` (dense) /
  `CompactMask.with_offset` (crops): shifted by the tile offset and clipped to `image_shape`. Boxes follow the
  existing supervision path. Output: dense `(K, H, W)` or `CropMasks` in the full image. Reference: a real
  `sv.InferenceSlicer` with a mask model stub, `compact_masks` off and on.

### supervision adapter

- `with_nms`, `with_nmm`, `with_soft_nms` stop delegating `Detections` that carry masks when the masks are dense
  `bool` or `CompactMask`; other mask dtypes are still delegated (supervision's own behavior). The output mask has the
  input's type. For `CompactMask` output, pixels, `offsets` and crop shapes equal supervision's result (union crops as
  `_compact_mask_union` builds them).
- `with_soft_nms` on masks uses IoU, as supervision does (it has no metric parameter).

### SAHI drop-in

`FastGreedyNMMPostprocess`, `FastNMMPostprocess`, `FastNMSPostprocess` stop delegating predictions with masks:
grouping as today; merged predictions are built with SAHI's own merge functions (`get_merged_mask` and friends) in the
same order SAHI's postprocess applies them, so the output equals SAHI 0.14.1 exactly. NMS selects only, so masks pass
through unchanged.

## Implementation shape

- Python: `python/fastpipo/_classify.py`, `_masks.py` (`CropMasks`, mask validation, dense ↔ crop), `_decode.py`
  (the four decoders); `masks=` threaded through `_api.py`, `_soft_nms.py`, `_tiles.py`; adapters in `supervision.py`
  and `sahi.py`. Exports in `__init__.py`.
- C++ (no Python headers): `include/fastpipo/masks/` for the bilinear kernel (and the per-pixel semantic / threshold
  variants), crop-wise overlap counting and the mask NMS / NMM / soft-NMS drivers; definitions in `src/core/masks.cpp`
  built at `-O3` like `pack.cpp` (nanobind builds the module at `-Os`). Bindings in `src/bindings/module.cpp`, GIL
  released.
- The bilinear kernel must give the same bits on every build path (scalar, any SIMD, x86 and ARM): `std::fma` or an
  explicit hardware FMA with the same rounding. How fast it is made is left to the builder.

## Tests

- Golden, bit-exact unless stated:
  - supervision 0.32.3: `mask_non_max_suppression`, `mask_non_max_merge` + `Detections.with_nmm`,
    `mask_soft_non_max_suppression`, `with_nms`/`with_nmm`/`with_soft_nms` on dense and `CompactMask` masks, IoU and
    IoS, per class and class-agnostic, both pixel-count dtypes (`H * W` above and below `2**24`), transitive groups;
    a real `sv.InferenceSlicer` with masks (`compact_masks` off and on) against `merge_tiles`.
  - SAHI 0.14.1 drop-in classes with masks against SAHI's own classes (equal `ObjectPrediction` boxes, scores,
    categories and `bool_mask`).
  - Ultralytics `process_mask_native` against `masks_from_prototypes` for several proto / original sizes, letterbox
    centered and not, non-square.
  - torchvision `paste_masks_in_image` + `> 0.5` against `paste_masks`; torch `F.interpolate` chains against
    `resize_masks` and `semantic_masks`.
  - **Pixel criterion for decoders:** binary masks must be equal except at pixels where the reference's value before
    thresholding is within `1e-5` (absolute) of the threshold; such pixels are counted and reported as ambiguous, as
    near-threshold pairs are today (the logits matmul and torch's 1-ulp shrink paths cannot be matched exactly).
    Argmax: same, with the top two class values within `1e-5`.
  - classify against torch softmax / sigmoid (1e-6 relative) and `torch.topk` on distinct scores.
- Property: `output="crop"` equals `CropMasks.from_dense` of `output="dense"` for every decoder; `CropMasks` dense
  round trip; mask NMS output is a subset; NMM groups disjoint and their union mask equals the OR of members; dense
  and crop inputs give identical results; results independent of input order after the tie rule.
- A NumPy implementation of the bilinear formula above is a test-only reference that needs no torch, so CI checks
  the kernel's bits on x86 and ARM even where torch-based goldens skip (my call). Its float32 FMA must be a correctly
  rounded emulation: a float64 product of two float32 values is exact, but adding the third term in float64 and then
  rounding to float32 can double-round, so the builder adds a correction (for example an exact error term with
  two-sum, rounding to odd) and checks it against `std::fma` on random and halfway cases before relying on it.
- C++ Catch2: bilinear kernel against hand-computed values (upscale, downscale, 1×1, size equal), crop overlap
  counting, NMS / NMM on small cases; ASan/UBSan as today.
- Validation: non-bool masks, shape mismatches, `ResizeCrop` meta, missing thresholds, invalid `CropMasks`, NaN/inf.

## Benchmarks

No speed gate (as v0.7). `benchmarks/results/v0.8/`, three levels, median and p95 with machine specs:

- Kernel: mask overlap / NMS / NMM vs supervision on 100, 500, 1,000 masks at 1080p and 4K, dense and `CompactMask`;
  decoders vs Ultralytics `process_mask_native`, torchvision `paste_masks_in_image`, torch interpolate + argmax (CPU).
- Full call: `with_nms` / `with_nmm` adapters vs supervision's own; SAHI drop-in with masks vs SAHI.
- End-to-end: `sv.InferenceSlicer(overlap_filter=NONE)` + `fastpipo.supervision` vs the slicer's own filter with a
  segmentation model. A model trained for dense scenes is preferred (`tech.md`); if none is available, a COCO model is
  used and the report says it undercounts. Report as measured, including where FastPiPo is not faster.

## Docs and records

- `docs/decisions.md` rows: instance masks enter scope (reverses the 2 Dec 2026 row); supervision 0.32.3 is the mask
  reference and why (with the SAHI hole / thin-line measurement); SAHI masks through SAHI's own merge; dense +
  `CropMasks`, output follows input; own bilinear kernel instead of cv2; `ResizeCrop` not mappable; required
  thresholds / activation; mask tie rule.
- `docs/semantics.md` (all rules above, the pixel criterion), `docs/architecture.md`, `.kiro/steering/product.md`
  ("Not in v1" no longer lists instance masks; roadmap), `structure.md` (new files), `README.md` (a post-processing
  section for classifiers and masks), `CHANGELOG.md` 0.8.0, version 0.8.0 everywhere v0.7 bumped it.

## Left to the builder

- File split inside `include/fastpipo/masks/`, the kernel speed-up approach, whether overlap counting uses bit-packed
  rows, and how `semantic_masks` avoids the full-size intermediates — provided results equal the reference rules.
- Benchmark datasets and model choice within the rules above.
