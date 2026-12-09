# FastPiPo

[![CI](https://github.com/panyapat-wongdee/fastpipo/actions/workflows/ci.yml/badge.svg)](https://github.com/panyapat-wongdee/fastpipo/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/fastpipo)](https://pypi.org/project/fastpipo/)
[![Python](https://img.shields.io/pypi/pyversions/fastpipo)](https://pypi.org/project/fastpipo/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/panyapat-wongdee/fastpipo/blob/main/LICENSE)

FastPiPo (Fast Pre/Post-processing) is a C++17 library with Python bindings for the pre- and
post-processing steps around deployed vision models. Since 0.7 it also prepares model input (resize, pad, channel
order, normalize, dtype, layout) for classifiers, detectors and segmentation models, and since 0.8 it post-processes classifier
output and segmentation masks (semantic and instance, including NMS and merging on masks). It covers merging detections from tiled
inference (NMS, NMM and greedy NMM on horizontal and oriented boxes) and, since 0.4, soft-NMS and
weighted box fusion for model ensembles and test-time augmentation, with exact compatibility with
[SAHI](https://github.com/obss/sahi) 0.14.2 (and 0.14.1), [supervision](https://github.com/roboflow/supervision)
0.33.1 (and 0.32.3) and [ensemble-boxes](https://github.com/ZFTurbo/Weighted-Boxes-Fusion) 1.0.11.
Where a reference changed behavior, the native functions default to the newest rule and keep the older one behind an
option, and the SAHI and supervision drop-ins follow the installed version (see "Reference versions" below).

Status: **0.18.0 (unreleased), early.** The API may change before 1.0.

**At a glance** (single machine, details under [Performance](#performance)):

- Greedy NMM postprocess 5.5× to 16.5× faster than SAHI's numba backend from 1,000 boxes, with
  bit-identical results.
- Up to 1.66× end to end on dense VisDrone images with `get_sliced_prediction` on a GPU.
- Drop-in for SAHI (`fastpipo.sahi.register()`) and supervision (`fastpipo.supervision.with_nmm`).
- Weighted box fusion 5× to 20× and soft-NMS 8.5× to 19× faster than ensemble-boxes, and 10× to 130× faster than
  supervision's soft-NMS and WBF, with bit-identical results; a one-line import change
  (`from fastpipo import ensemble_boxes`). The end-to-end gain is smaller (1.2× to 1.45× for a three-pass
  TTA on dense VisDrone images), see [Performance](#performance).
- Since 0.5, the same for rotated and quadrangle fusion (9× to 64× faster than ensemble-boxes) and oriented
  soft-NMS (310× to 690× faster than supervision's).
- Since 0.6, the same for 3D and 1D fusion (`weighted_boxes_fusion_3d` and `_1d`), also as the native call
  `fpp.weighted_boxes_fusion` on `(N, 2, 3)` boxes and `(N, 2)` line segments. Speedups are in
  [Performance](#performance).
- Since 0.7 (unreleased), `fpp.Preprocessor` prepares input for any model family and maps boxes back to the original image
  ([Preprocessing](#preprocessing)). Speed is a by-product: 2.6× to 7.9× faster than the usual NumPy chain and 1.3× to 2.1× faster than
  `cv2.dnn.blobFromImages` on a plain resize ([measured](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.7/README.md)).

## The problem

Tiled inference (slicing a large image, running the model on each tile, and merging the results)
produces thousands of overlapping boxes on dense scenes. SAHI and supervision merge them in Python
and NumPy. On a GPU, where the model itself is fast, that merge step is a visible part of the
total time.

FastPiPo does the merge in C++ on arrays. Its results are bit-identical to the reference
libraries: keepers, their order, group members, classes, scores and merged boxes (see "Precision"
below for the one case where SAHI's own backends disagree). The golden tests check this on both SAHI
backends, on supervision, and on real VisDrone detections.

Ultralytics' built-in tiling (`model.predict(tile=...)`) has its own merge, which FastPiPo reproduces exactly (see "Ultralytics tiling") so that
the layout and the merge are available as arrays, without Ultralytics, in your own runtime.

## Install

```bash
pip install fastpipo
```

Wheels are published for Linux (glibc 2.28 or newer, and musl, x86_64 and aarch64), macOS arm64 (11.0 or newer)
and Windows x86_64, for Python 3.10 to 3.14. On other platforms pip builds from the source distribution, which
needs a C++17 compiler.

From a clone of this repository (needs a C++17 compiler, CMake 3.26 or newer, and Python 3.10 or
newer):

```bash
pip install scikit-build-core nanobind cmake ninja numpy
pip install --no-build-isolation .
```

NumPy 1.26 and 2.x are supported with the same build. SAHI and supervision are optional and are
imported only by the adapter modules.

## Ways to use it

### 1. Arrays (the fast path)

Take the model's per-tile outputs as arrays and merge them without creating Python objects.

```python
import numpy as np
import fastpipo as fpp

# Per-tile detections in tile coordinates, rows of all tiles concatenated.
boxes = np.array([[5, 0, 15, 10], [0, 0, 10, 10], [100, 100, 110, 110]], dtype=np.float32)
scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
class_ids = np.array([0, 0, 1])
tile_counts = [1, 2]                  # rows per tile
tile_offsets = [[0, 0], [5, 0]]       # (x, y) of each tile in the full image

result = fpp.merge_tiles(
    boxes, scores, class_ids, tile_counts=tile_counts, tiles=tile_offsets,
    image_shape=(3000, 4000), method="greedy_nmm", threshold=0.5, metric="ios",
)
result.boxes, result.scores, result.class_ids   # merged detections (class_ids is None without class ids)
result.keep                                      # input row of each kept box
result.groups                                    # members per kept box, the keeper first (CSR arrays)
```

`merge_tiles` applies SAHI's clamp, filter and offset steps, then merges; with SAHI semantics the
result boxes and scores are float64, like SAHI's `ObjectPrediction` values. With
`semantics="supervision"` it shifts boxes the way `sv.InferenceSlicer` does instead (no clamp, no
filter, NumPy type promotion). If your boxes are already in full-image coordinates, call the
functions directly:

```python
fpp.nms(boxes, scores, class_ids, threshold=0.5, metric="iou")      # a MergeResult; .keep are the kept indices
fpp.greedy_nmm(boxes, scores, class_ids, threshold=0.5, metric="ios")
fpp.nmm(boxes, scores, class_ids, threshold=0.5, metric="ios")       # transitive NMM (SAHI's NMM)
fpp.nmm(boxes, scores, class_ids, recheck_match=False)              # NMM as in SAHI 0.14.2 (PR #1524)
```

float32 and float64 C-contiguous arrays are used without a copy. Boxes are `(N, 4)` xyxy.
`class_agnostic=True` ignores class ids. `fpp.sahi.nms/greedy_nmm/nmm` take SAHI's `(N, 6)` arrays.

#### Oriented boxes

`(N, 4, 2)` corner arrays are supported by `nms`, `greedy_nmm`, `soft_nms` and `merge_tiles` with supervision
semantics, which is the default for that shape. The results match supervision's (0.32.3 and 0.33) oriented-box
filters bit for bit (corners, envelopes, scores, classes) whenever the scores within a class are
distinct. With tied scores supervision orders them with an unstable sort, so its output can differ.

```python
corners = np.array([[[0, 0], [40, 0], [40, 10], [0, 10]],
                    [[1, 0], [41, 0], [41, 10], [1, 10]]], dtype=np.float32)   # (N, 4, 2)
scores = np.array([0.9, 0.8], dtype=np.float32)
r = fpp.greedy_nmm(corners, scores, class_ids=None, threshold=0.5, metric="iou")
r.boxes   # (K, 4, 2) merged corners
r.xyxy    # (K, 4) envelopes of the merged corners
fpp.nms(corners, scores, threshold=0.5).keep    # indices of kept boxes
```

`fpp.soft_nms(corners, scores, class_ids, sigma=0.5)` reproduces supervision's oriented soft-NMS and returns
float64 scores; `semantics="ensemble_boxes"` raises `ValueError` there (ensemble-boxes has no oriented
soft-NMS), and `fpp.weighted_boxes_fusion` on corners raises `NotImplementedError` (neither reference defines it;
use the rotated and quadrangle functions of `fastpipo.ensemble_boxes`, section 4).

`semantics="sahi"` with oriented boxes raises `ValueError`: SAHI has no oriented-box geometry (it
merges the axis-aligned envelopes, which the SAHI classes already reproduce). `fpp.nmm` raises too,
because supervision has no transitive NMM. Corners must form convex quadrilaterals; this is not
checked. See `docs/semantics.md` for the rules.

#### Cutting tiles without SAHI or supervision

`fpp.tile_grid` computes the tile layout of SAHI (`semantics="sahi"`, overlap as a ratio) or of
`sv.InferenceSlicer` (`semantics="supervision"`, overlap in pixels) exactly, `fpp.crop_tiles` returns
views of the image, and `merge_tiles` takes the layout directly (offsets, semantics and image shape
come from it):

```python
tiles = fpp.tile_grid(image.shape[:2], 512, overlap_ratio=0.2).with_full_image()
crops = fpp.crop_tiles(image, tiles)          # views, no copy; the last one is the whole image
# ... run your model on each crop; concatenate boxes, scores, class_ids; count rows per crop ...
result = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles)

tiles = fpp.tile_grid(image.shape[:2], 512, overlap_px=100, semantics="supervision")
# a pair (tile size or overlap) needs order="hw" or order="wh"; scalars do not
tiles = fpp.tile_grid(image.shape[:2], (512, 384), overlap_px=(100, 80), order="wh", semantics="supervision")
```

Call `with_full_image()` only for more than one tile: SAHI skips its full-image pass when there is a
single slice, and `InferenceSlicer` has no full-image pass at all. Only tile positions match the references. `crop_tiles` does no channel conversion, so pass an
HWC image (or `layout="chw"`). `tile_size=None` selects SAHI's automatic resolution. Tile cutting
takes about 0.1 to 0.3 ms per image; it is not where the time goes ([`benchmarks/results/v0.2/`](https://github.com/panyapat-wongdee/fastpipo/tree/4feadc5/benchmarks/results/v0.2/)).

### 2. SAHI drop-in classes

```python
import fastpipo.sahi
from sahi.predict import get_sliced_prediction

fastpipo.sahi.register()          # replaces GREEDYNMM, NMM and NMS in SAHI's lookup table
result = get_sliced_prediction(image, detection_model, postprocess_type="GREEDYNMM")
fastpipo.sahi.unregister()        # restores SAHI's classes
```

Or use `FastGreedyNMMPostprocess`, `FastNMMPostprocess` and `FastNMSPostprocess` directly. They
build `ObjectPrediction` objects only for output boxes and hand predictions with masks to SAHI.
`register()` is explicit; importing FastPiPo changes nothing.

### 3. supervision

```python
import fastpipo.supervision as fsv

merged = fsv.with_nmm(detections, threshold=0.5, overlap_metric="IOS")
kept = fsv.with_nms(detections, threshold=0.5)
```

These take the same arguments as `Detections.with_nmm` and `with_nms` and return the same
`Detections` (tracker ids, `data` columns and metadata of the winners included), also for oriented
boxes (`data["xyxyxyxy"]`). Masks (dense or `CompactMask`) are handled natively since v0.8. Integer boxes and
corners, mixed float dtypes and other unusual inputs are passed to supervision's own method.

With `InferenceSlicer`, turn its own filter off and merge afterwards:

```python
import supervision as sv
import fastpipo.supervision as fsv

slicer = sv.InferenceSlicer(callback=callback, slice_wh=(512, 512), overlap_wh=(100, 100),
                            overlap_filter=sv.OverlapFilter.NONE)
detections = fsv.with_nmm(slicer(image), threshold=0.5, overlap_metric="IOS")
# same result as InferenceSlicer(..., overlap_filter=sv.OverlapFilter.NON_MAX_MERGE,
#                                iou_threshold=0.5, overlap_metric="IOS")(image)
```

FastPiPo orders equal scores deterministically (SAHI's tie rule); supervision uses an unstable
sort, so the two agree whenever scores are distinct.

The same module has `with_soft_nms` (Gaussian soft-NMS of `Detections`, also for oriented boxes, with an
optional `score_threshold`) and array versions of supervision's `box_soft_non_max_suppression`,
`oriented_box_soft_non_max_suppression` and `box_weighted_box_fusion`; `fpp.merge_tiles(..., method="soft_nms")` and `method="wbf"` do the
same on per-tile arrays.

### 4. ensemble-boxes drop-in

```python
from fastpipo import ensemble_boxes as ensemble_boxes   # instead of: import ensemble_boxes

boxes, scores, labels = ensemble_boxes.weighted_boxes_fusion(
    boxes_list, scores_list, labels_list, weights=[2, 1], iou_thr=0.55, skip_box_thr=0.0,
    conf_type="box_and_model_avg",
)
```

`weighted_boxes_fusion`, `non_maximum_weighted`, `weighted_boxes_fusion_experimental`, `soft_nms`,
`nms`, `nms_method` and, since 0.5, `weighted_boxes_fusion_rotated` (boxes `cx, cy, w, h, angle` in
degrees, normalized by one scale) and `weighted_boxes_fusion_quadrangle` (8 coordinates) and, since 0.6,
`weighted_boxes_fusion_3d` (`x1, y1, z1, x2, y2, z2`) and `weighted_boxes_fusion_1d` (`x1, x2`) take the same arguments as ensemble-boxes 1.0.11 and return the same arrays
bit for bit (same dtypes, the same prefilter, swap, clamp and zero-area skip, the same warnings).
Differences, all listed in `docs/semantics.md`: `exit()` calls raise `ValueError`, `print()` messages
are not reproduced, NaN and inf raise only where they would make the result meaningless, equal
scores are ordered like ensemble-boxes does: the drop-in calls the reference's own `argsort` (NumPy's on the
reference's array layout, numba's for `nms`), so it matches exactly with tied scores on the same NumPy and numba versions and machine
(`nms` needs numba installed for this; without it equal scores follow FastPiPo's rule and a `UserWarning` says so), and integer or bool scores
in `soft_nms` and `nms` are converted to float64 (the reference would truncate them at every step).
`ensemble-boxes` is not a dependency of FastPiPo. For the rotated, quadrangle, NMW, experimental WBF, NMS and
soft-NMS functions "bit for bit" holds whenever the weighted scores are distinct: equal scores (common with float16
or quantized scores) are ordered by FastPiPo's rule, which can change which boxes join a cluster.

For arrays in your own coordinates use `fpp.soft_nms`, `fpp.weighted_boxes_fusion` and
`fpp.non_maximum_weighted` (`semantics="supervision"` or `"ensemble_boxes"`); they do not clamp to
[0, 1].

### 3D and 1D fusion (native)

`fpp.weighted_boxes_fusion` also takes `(N, 2, 3)` boxes (a min corner and a max corner, each `x, y, z`; the
ensemble-boxes rows `x1, y1, z1, x2, y2, z2` become `rows.reshape(-1, 2, 3)`) and `(N, 2)` line segments. They use the
ensemble-boxes rule of `weighted_boxes_fusion_3d` and `_1d` (`semantics=None` resolves to it) and the input as given,
without clamping to [0, 1]:

```python
result = fpp.weighted_boxes_fusion(
    boxes,                       # (N, 2, 3) float, or (N, 2) for line segments
    scores, class_ids, threshold=0.3, model_ids=model_ids, model_weights=[1.0, 1.0, 1.0],
)
result.boxes, result.scores, result.class_ids   # (K, 2, 3), (K,), (K,) int64; result.groups lists the members
```

Equal scores: the native call orders them with FastPiPo's tie rule, so its result does not depend on the input order
(`fastpipo.ensemble_boxes` follows ensemble-boxes' own NumPy `argsort` instead). With tied scores the two can fuse in
a different order and give a different number of clusters; both are valid. Use the drop-in when you need
ensemble-boxes' exact result.

`(N, 6)` arrays are rejected, because they are the shape of SAHI predictions. The other functions (`nms`, `greedy_nmm`,
`soft_nms`, ...) raise `NotImplementedError` on these shapes: no reference defines them there. 3D `conf_type` is `avg` or
`max`; 1D has all four of ensemble-boxes.

## Using the C++ library

The core has no Python dependency. Install it with CMake and link the exported target:

```bash
cmake -S . -B build -DFASTPIPO_BUILD_PYTHON=OFF
cmake --build build
cmake --install build --prefix /path/to/prefix
```

```cmake
find_package(fastpipo 0.13 CONFIG REQUIRED)   # 0.x: a request for 0.13 accepts 0.13.x only
target_link_libraries(app PRIVATE fastpipo::fastpipo)
```

```cpp
#include "fastpipo/merge.hpp"
// fastpipo::merge<fastpipo::HbbGeometry<float>, float>(boxes, scores, class_ids, n, options);
```

The target carries `-ffp-contract=off` (`/fp:precise` on MSVC) as a public compile option. Keep it: the geometry
classes are header templates, and a fused multiply-add in your own instantiation would change the bits that the golden
tests pin. `tests/cmake/consumer/` is a complete example and runs in CI.

## Preprocessing

`fpp.Preprocessor` is configured once and called on one image or a list of images. It resizes, pads, reorders channels,
normalizes, casts and lays out the batch, and returns `meta` to map boxes back to the original image. Resizing uses
`cv2.resize`: install `opencv-python` or `opencv-python-headless` (one of them, imported only when a mode resizes).
The channel orders have no default, because guessing them gives silently wrong colors.

```python
import cv2
import fastpipo as fpp

img = cv2.imread("street.jpg")                        # BGR uint8

pre = fpp.Preprocessor(
    resize=fpp.Letterbox(640, pad_value=114),
    normalize="unit",                                 # divide by 255
    input_order="bgr",                                # required, no default
    output_order="rgb",                               # required, no default
)
x, meta = pre(img)                                    # float32 (1, 3, 640, 640)

boxes = model(x)                                      # xyxy in model-input pixels, shape (N, 4) or (N, 4, 2)
boxes = meta.to_original(boxes)                       # back in the original image
```

| Resize mode | What it does |
| --- | --- |
| `fpp.Resize(size)` | stretch to `size` |
| `fpp.Letterbox(size, square=True, stride=32, pad_value=114, center=True, scaleup=True)` | keep the aspect ratio, pad (`square=False`: pad to a multiple of `stride` only) |
| `fpp.ResizeShorter(short, max_size=None, stride=1, pad_value=0)` | shorter side to `short`, capped by `max_size` (Detectron2 rule); batches pad to the largest image |
| `fpp.ResizeCrop(short, crop)` | shorter side to `short`, then center crop (torchvision rule) |
| `fpp.NoResize(stride=1, pad_value=0)` or `resize=None` | keep the size |

`normalize` is a preset name (`"none"`, `"unit"`, `"signed"`, `"imagenet"`, `"imagenet_255"`, `"caffe"`, `"clip"`),
`fpp.Normalize(divisor, mean, std)` with a number or one value per output channel (in `output_order`),
or `fpp.Normalize.per_image()`; `fpp.Quantize(scale, zero_point)` gives `int8` / `uint8` output. The formula is
`(x / divisor - mean) / std` in float32, so the result equals torchvision's `ToTensor` + `Normalize`, Ultralytics' `/ 255`
and a torch reimplementation of Detectron2's `(x - mean) / std` bit for bit (Detectron2 itself is not installed in the tests). `pad_value` is in pixel units before normalization (a number or one per
channel); `pad_value="mean"` pads with a normalized 0. Inputs are `uint8`, `uint16` or `float32` NumPy arrays (any strides)
or PIL images; `layout` is `"nchw"` or `"nhwc"`; `dtype` is `"float32"`, `"float16"`, `"uint8"` or `"int8"`;
`pre(images, out=buffer)` fills a preallocated array; `workers=N` runs the images of a batch on N threads (default 1; it pays off for large per-image work). Gray input to a 3-channel model needs `gray_to_3ch=True`.
`pre.to_dict()` / `Preprocessor.from_dict()` save and restore the configuration, and `meta.to_dict()` the per-image metadata.

Not included: converting color to gray, GPU tensors,
augmentation. The rules and their tests are in `docs/semantics.md` ("v0.7 preprocessing rules").

## Classification and masks

Classifier output, segmentation maps and instance masks, back in the original image. Everything takes NumPy arrays and the
`meta` that `fpp.Preprocessor` returned. There are no defaults for what depends on the model: the activation of a classifier
and the threshold of a mask have to be given.

```python
import fastpipo as fpp

# classifier: logits (B, K) -> probabilities and top-k; multi-label with a threshold
r = fpp.classify(logits, activation="softmax", top_k=5)       # r.probs, r.indices, r.scores
labels = r.above(0.3)                                          # CSR: labels.indptr, .indices, .scores

# semantic segmentation: logits (C, h, w) -> int32 class map (H, W) in the original image
labels = fpp.semantic_masks(logits, meta)                      # one channel: threshold=0.0 gives a bool mask

# instance masks
masks = fpp.masks_from_prototypes(protos, coefficients, boxes, meta)   # YOLO-seg
masks = fpp.paste_masks(mask_probs, boxes, (H, W), threshold=0.5)      # Mask R-CNN
masks = fpp.resize_masks(mask_logits, meta, threshold=0.0)             # SAM, Mask2Former, DETR style (N, h, w)

# resize rule of every resize in the chain: "bilinear" (default, torch), "nearest" (torch) or "nearest_cv2" (cv2.INTER_NEAREST)
m384 = fpp.resize_masks(mask_logits, meta384, threshold=0.0, chain="direct")                          # Mask2Former instances: bilinear to 384,
masks = fpp.resize_masks(m384.astype("float32"), meta, threshold=0.5, chain="direct", mode="nearest")  # then nearest to the image size

# a ResizeCrop meta needs outside=: the value of the part of the image the crop cut off
masks = fpp.resize_masks(mask_logits, crop_meta, threshold=0.0, outside=False)
labels = fpp.semantic_masks(logits, crop_meta, outside=255)    # a class label for C >= 2

# the same functions with output="crop" return fpp.CropMasks (one crop per mask) instead of (N, H, W) bool;
# resize_masks decodes only a window around each mask for it (25-46x faster than the dense decode on small masks)

# pairwise IoU / IoS as the full (N, M) matrix, bit for bit with supervision (0.33; the mask union differs from 0.32.3 by up to 1 float32 ulp on huge masks)
iou = fpp.box_iou(boxes_a, boxes_b)                  # (N, 4) HBB -> float32, (N, 4, 2) OBB corners -> float64
iou = fpp.mask_iou(masks_a, masks_b, metric="ios")   # dense bool (N, H, W) or fpp.CropMasks -> float64

# NMS, merging and soft-NMS decided on the masks (supervision 0.33 semantics, bit for bit with distinct scores)
r = fpp.nms(boxes, scores, class_ids, masks=masks, threshold=0.5)   # r.keep, r.masks
r = fpp.greedy_nmm(boxes, scores, class_ids, masks=masks, threshold=0.5, metric="ios")   # r.masks: merged masks
r = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles, masks=tile_masks, method="greedy_nmm")
# tiles is an fpp.Tiles (its image_shape is used); with an array of offsets pass image_shape=(H, W) instead
```

`masks=` takes `(N, H, W)` bool or `fpp.CropMasks` and the result has the same form (for `merge_tiles`, a list with one entry per tile: the result is dense only when every entry was dense, else `CropMasks`). `fpp.supervision.with_nms`,
`with_nmm` and `with_soft_nms` handle masked `sv.Detections` (dense bool or `CompactMask`; `fpp.supervision.from_compact_mask`
and `to_compact_mask` convert), and `fpp.sahi.Fast*Postprocess` accept predictions with masks: FastPiPo finds the groups and
SAHI's own `merge_object_prediction_pair` merges them, because SAHI merges masks as polygons (measured on SAHI 0.14.1:
it fills holes and drops 1-pixel lines; SAHI #1526 in 0.14.2 changed the polygon conversion), which a pixel rule
cannot reproduce.

Known differences from the references:

- `masks_from_prototypes` follows Ultralytics' `process_mask_native`. `model.predict()` switches to `process_mask_local` when
  `N * H * W` is large, and that path differs by a few pixels.
- `paste_masks` returns an empty mask for a box fully outside the image (torchvision raises).
- The bilinear kernel equals torch bit for bit on upscales from 28 pixels and on common letterbox shrinks; tiny inputs,
  height-only and strong shrinks can differ by 2 ulp, so a pixel whose value is within about 1e-7 of the threshold may flip.
- Metadata from `fpp.ResizeCrop` raises in the mask decoders unless `outside=` is given (the cut-off pixels are unknown; the fill is FastPiPo's own rule, there is no reference, see `docs/semantics.md`).
- `fpp.box_iou` and `fpp.mask_iou` follow supervision, not torchvision (`torchvision.ops.box_iou` rounds differently); `box_iou` on `(N, 8)` raises (use `reshape(-1, 4, 2)`), and inverted HBB boxes count as zero area.
- `semantics="sahi"` with `masks=` raises; use the SAHI drop-in classes.
- Greedy NMM on masks tests every remaining mask against the group's union in each round, so its worst case grows with the square of the number of masks: 5,000 masks spread over a 1080p image take 0.15 to 0.26 s, 5,000 packed into 300×300 pixels take up to 1.9 s ([`benchmarks/results/v0.8/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.8/README.md)).
- `semantic_masks` keeps every class at the model-input size in float32 (150 classes at 1280×1280 is about 1 GB); nothing is stored at the original size.

Rules: `docs/semantics.md` ("v0.8 classification and mask rules"), `docs/decisions.md`. Measured numbers, including where FastPiPo is
not faster (the SAHI drop-in with masks is about 1.05×, because SAHI's polygon merge dominates; with `compact_masks=True` the
slicer end to end is equal): [`benchmarks/results/v0.8/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.8/README.md).

## Decoding raw detector outputs

A deployed detector (ONNX Runtime, TensorRT, OpenVINO, a torch model exported without its post-processing) returns raw head
tensors. These functions turn them into detections with the result of the training library's own post-processing, from NumPy
arrays and without importing it. Every decoder takes batched arrays (one image is `x[None]`) and returns one
`fpp.DetectionResult` per image: `boxes`, `scores`, `class_ids`, `index` (the source row: anchor, query or proposal) and
`extra` (the extra channels of a YOLO row, such as mask coefficients or pose values). Speed is a by-product
([`benchmarks/results/v0.13/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.13/README.md)); the gate is equality with the reference.

```python
import fastpipo as fpp

# Ultralytics YOLO (v8, 11, -seg, -pose): (B, 4 + nc + E, A) as the exported model emits it
dets = fpp.decode_yolo(pred, score_threshold=0.25, iou_threshold=0.5, num_classes=80, meta=metas)   # = non_max_suppression
obb = fpp.decode_yolo(pred, rotated=True)               # YOLO-OBB: boxes (K, 5) xywhr, probiou NMS
e2e = fpp.decode_end2end(pred)                          # YOLO26, YOLOv10: (B, N, 6), no NMS needed

# transformers: DETR (softmax) and the sigmoid top-k models (RT-DETR, D-FINE, Deformable and Conditional DETR)
dets = fpp.decode_detr(logits, boxes, target_sizes=[(480, 640)])
dets = fpp.decode_detr_topk(logits, boxes, top_k=None, target_sizes=[(480, 640)])   # top_k=100 for Deformable DETR

# torchvision heads; anchors come from fpp.grid_anchors / fpp.ssd_default_boxes when the export has none
anchors = fpp.grid_anchors((800, 1088), feature_sizes, sizes, aspect_ratios)         # bit-exact AnchorGenerator
dets = fpp.decode_retinanet(cls_logits, bbox_regression, anchors, level_sizes, image_sizes)
dets = fpp.decode_fcos(cls_logits, bbox_regression, bbox_ctrness, anchors, level_sizes, image_sizes)
dets = fpp.decode_ssd(cls_logits, bbox_regression, default_boxes, image_sizes)
dets = fpp.decode_faster_rcnn(class_logits, box_regression, proposals, image_sizes)  # the RPN stage is not reproduced

# hand over to supervision, or to merge_tiles / masks_from_prototypes
import supervision as sv
d = dets[0]
detections = sv.Detections(xyxy=d.boxes, confidence=d.scores, class_id=d.class_ids)
masks = fpp.masks_from_prototypes(protos, d.extra, d.boxes, meta)    # YOLO-seg: extra holds the 32 coefficients

# NMS with torchvision's rule (exact with distinct scores; see Equality below for ties), and a cap on the rows
keep = fpp.nms(boxes, scores, class_ids, semantics="torchvision", threshold=0.5, max_det=300).keep
```

- Parameter names follow the native API, not the reference: `conf_thres -> score_threshold`, `iou_thres -> iou_threshold`,
  `agnostic -> class_agnostic`, `nc -> num_classes`, `score_thresh -> score_threshold`, `nms_thresh -> iou_threshold`,
  `detections_per_img -> max_det`, `threshold -> score_threshold` (DETR). Defaults are the references' defaults (the
  builders' for torchvision; `ssdlite320_mobilenet_v3_large` overrides the SSD ones, see the docstring of `decode_ssd`).
- `meta=` (`ImageMeta` / `BatchMeta` from `fpp.Preprocessor`) maps boxes to the original image; the torchvision decoders also take
  `original_sizes=` (`resize_boxes`, bit for bit). `extra` is not mapped; YOLO-pose keypoints are decoded and mapped with
  `keypoint_shape=` (see "Keypoints and pose").
- Equality: selection-only results (YOLO, end-to-end, anchors, DETR and FCOS boxes) are bit-exact. Scores that pass through
  an activation agree with torch within a measured bound (sigmoid 4 ulp, softmax 8 ulp): torch's vectorized `exp` depends on the
  CPU, so the last bits cannot be copied. Where scores tie (INT8 or fp16 heads) torch's `topk`, `argsort` and the unstable sort
  of `batched_nms` above 1,000 boxes have no defined order: FastPiPo orders ties by ascending index, returns the same number of rows
  and the same score sequence, but can pick other tied rows at a top-k, `max_nms` or `max_det` cut (78% to 100% of the rows
  identical in the goldens with logits rounded to 1/4 and 1/16). `docs/semantics.md` lists every rule.
- Not reproduced: Ultralytics' `max_time_img` limit, the Faster R-CNN RPN, mask pasting.

## Keypoints and pose

OKS NMS and soft OKS NMS equal to mmpose 1.3.2 (`oks_nms`, `soft_oks_nms`), keypoints carried through the merge functions, and
the decoders of pose models. Speed is a by-product ([`benchmarks/results/v0.14/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.14/README.md)); the gate is equality with the reference.

```python
import fastpipo as fpp

# OKS NMS of one image: keypoints (N, K, 2 or 3), scores (N,); areas default to CocoMetric's extent area
r = fpp.oks_nms(keypoints, scores, threshold=0.9, areas=box_areas, visibility_threshold=0.3)   # mmpose oks_nms
r.keep, r.keypoints, r.groups                                  # kept rows, their keypoints, who each one removed
s = fpp.soft_oks_nms(keypoints, scores, sigma=0.9, max_det=20)   # mmpose soft_oks_nms; s.order is its return value

# tiled pose inference: shift the keypoints with the tile offsets and merge by OKS instead of box overlap
r = fpp.merge_tiles(boxes, scores, tile_counts=counts, tiles=tiles, method="nms", metric="oks", keypoints=kpts)

# keypoints next to the box functions: the boxes decide, the result carries the kept rows' keypoints
r = fpp.nms(boxes, scores, class_ids, keypoints=kpts)           # also greedy_nmm (the keeper's keypoints) and soft_nms

# YOLO-pose and end-to-end pose models: the last K * D extra channels become result.keypoints, mapped with meta
dets = fpp.decode_yolo(pred, keypoint_shape=(17, 3), meta=metas)          # = PosePredictor + ops.scale_coords
dets = fpp.decode_end2end(pred, keypoint_shape=(17, 3), meta=metas)
pts = metas[0].points_to_original(points, clip=True)                      # any (..., D >= 2) points, public

# Keypoint R-CNN: the box stage first, then the heatmaps (bicubic upsampling fused with the argmax, bit-exact with torch)
boxes = fpp.decode_faster_rcnn(class_logits, box_regression, proposals, image_sizes)
dets = fpp.decode_keypoint_rcnn(keypoint_logits, boxes, image_sizes, original_sizes=original_sizes)

# supervision
import fastpipo.supervision as fsv
kp = fsv.key_points_with_nms(key_points, threshold=0.5)                   # bit-exact with KeyPoints.with_nms
kp = fsv.key_points_with_oks_nms(key_points, threshold=0.9, soft=False)
```

- OKS is a metric for NMS and soft-NMS only, and class-agnostic: no reference defines OKS merging, so `metric="oks"` with NMM,
  greedy NMM or WBF raises. Keypoints are carried, never merged (a greedy NMM group keeps its keeper's), and `merge_tiles(method="wbf",
  keypoints=)` raises. `merge_tiles` shifts keypoints by the tile offset (float64 add, cast back); `metric="oks"` uses each row's box
  area as the OKS scale.
- The OKS is mmpose's, not COCOeval's. Keypoints, scores and areas keep float32 or float64 as given (their promotion decides bits of
  the reference), the threshold compares as float32, and tied scores are processed in descending index order (mmpose's own order with
  ties depends on the NumPy build).
- A person cut by a tile border has a partial skeleton whose OKS against the full one can stay under the threshold, so both
  survive; the seam measurement in [`benchmarks/results/v0.14/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.14/README.md) counts how often on synthetic skeletons.
- Equality: OKS NMS `keep` equals mmpose's (cases with an OKS within 1e-6 of the threshold are counted as ambiguous; none occurred
  in the goldens); soft OKS kept scores agreed within 6.25 float32 ulp in the goldens (bound 8; NumPy's float32 `exp` is SIMD and differs from libm by up to 2 ulp per rescore); YOLO-pose keypoints equal
  `ops.scale_coords` bit for bit; Keypoint R-CNN keypoints and scores equal torchvision bit for bit on the x86-64 torch build the
  goldens ran on (the kernel reproduces its fused multiply-adds; another torch build may round differently, see
  `docs/semantics.md`).

## Top-down pose and RTMO

Crops per person box, the inverse maps, and the decoders of RTMPose / RTMW / DWPose (SimCC), ViTPose and RTMO, each equal to its
reference (rtmlib 0.0.16, transformers 5.26). Speed is a by-product ([`benchmarks/results/v0.15/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.15/README.md)); the gate is equality.
The crop pixels come from `cv2.warpAffine`: install `opencv-python` or `opencv-python-headless` (FastPiPo does not depend on it). rtmlib's
`model_input_size` is `(w, h)`; FastPiPo's `input_size` is `(h, w)`.

```python
# rtmlib-style: crop per box, float64 normalization, model, SimCC decode
crops, meta = fpp.top_down_crop(image_bgr, boxes_xyxy, input_size=(256, 192), rule="rtmlib")
pre = fpp.Preprocessor(resize=None, normalize=fpp.Normalize(1.0, (123.675, 116.28, 103.53), (58.395, 57.12, 57.375), arithmetic="float64"),
                       input_order="bgr", output_order="bgr")
batch, _ = pre(list(crops))                              # (N, 3, 256, 192) float32, the bits rtmlib feeds the model
pose = fpp.decode_simcc(simcc_x, simcc_y, meta)           # pose.keypoints (N, K, 2), pose.scores (N, K)

# transformers ViTPose: COCO xywh boxes, RGB image, fused normalization constants
crops, meta = fpp.top_down_crop(image_rgb, boxes_xywh, input_size=(256, 192), rule="transformers", box_format="xywh")
pre = fpp.Preprocessor(resize=None, normalize=fpp.Normalize.transformers(proc.image_mean, proc.image_std), input_order="rgb", output_order="rgb")
pose = fpp.decode_vitpose(heatmaps, meta)                 # the rule follows meta.rule ("rtmlib" blurs with cv2)

# RTMO: Letterbox(floor) is rtmlib's preprocessing; ratio= or meta= undoes it
pre = fpp.Preprocessor(resize=fpp.Letterbox(640, center=False, pad_value=114, rounding="floor"), normalize=fpp.Normalize(),
                       input_order="bgr", output_order="bgr")
dets = fpp.decode_rtmo(det_outputs, pose_outputs, ratio=ratio)   # boxes, keypoints, keypoint_scores per image
```

- `pose.keypoints_with_scores()` gives the `(N, K, 3)` layout of `fpp.oks_nms(visibility_threshold=)`.
- Joints at location -1 (score <= 0) are decoded inside each box, so a result never depends on the other boxes of the call; transformers
  called with several boxes differs for those joints only (`docs/semantics.md`). `decode_rtmo` returns no rows where rtmlib returns one zero row.
- Not included: flip test-time augmentation, 3D SimCC (RTMPose3d / RTMW3D). `decode_simcc` is on par with rtmlib's loop; the input path, the transformers ViTPose rule and RTMO are faster
  ([`benchmarks/results/v0.15/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.15/README.md), level 3 not measured).

## Ultralytics tiling

Ultralytics 8.4.222 tiles on its own (`model.predict(tile=640)`, `model.val(tile=640)`). FastPiPo reproduces its layout and its tile merge as arrays (written from the
behavior, no Ultralytics code; Ultralytics is AGPL-3.0), for people who run their own runtime (ONNX Runtime, TensorRT, a server) and want Ultralytics' tiling without depending on Ultralytics.

```python
tiles = fpp.tile_grid(image.shape[:2], 640, semantics="ultralytics")        # equals ultralytics.data.utils.tile_windows
crops = fpp.crop_tiles(image, tiles)
# ... run the model on every crop, decode (fpp.decode_yolo), concatenate the boxes in tile order ...
result = fpp.merge_tiles(boxes, scores, class_ids, tile_counts=counts, tiles=tiles, threshold=0.7, max_det=300)
# xyxy (N, 4) or xywhr (N, 5) boxes, keypoints=, masks=; result.keep, .boxes, .scores, .class_ids, .keypoints, .masks
depth = fpp.merge_tile_maps(depth_tiles, tiles, mode="blend")               # semantic maps: mode="center"
```

- The merge equals Ultralytics' for xyxy boxes bit for bit (rows, order, boxes, scores, classes, keypoints, mask rois) on the CPU, for detection, pose, segmentation, semantic maps and depth. Oriented boxes (xywhr) use NumPy's
  `cos`, `sin` and `exp`, so a pair within 1e-5 of the threshold can differ. torchvision's CUDA NMS decides some pairs within float32 rounding of the threshold differently from its CPU kernel (165 of 6,000
  constructed near-threshold pairs, none in 72 random scenes); `fpp.merge_tiles` follows the CPU kernel.
- **There is no `model.predict` adapter, on purpose.** FastPiPo had one during development (it replaced `ultralytics.utils.ops.merge_tiles` and returned identical results) and it was removed before release: on
  VisDrone mosaics of 3840 x 2160 and 5760 x 3240 with real detections, Ultralytics' own merge takes 2 to 40 ms of a 0.36 to 3.5 s `predict`, and swapping it gave 0.97x to 1.02x end to end
  ([`benchmarks/results/v0.16/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.16/README.md)). The test suite keeps the adapter as a shim to prove equality through the real `predict`, `val` and tracking paths.
- The merge is much cheaper in FastPiPo (30 to 65 times on synthetic scenes where 12 to 14 % of the boxes are cut by a window edge: 1.6 ms against 94 ms at 1,600 rows), but that only matters if you merge many such rows yourself.
- `probs` (classification) has no array function: `np.mean(probs, axis=0)` agrees with torch's mean up to the last bits.

## Semantics

`semantics="sahi"` (default) and `semantics="supervision"` select which library's behavior is
reproduced. They differ, on purpose:

| | `"sahi"` | `"supervision"` |
| --- | --- | --- |
| Metric | in the input dtype (float32 stays float32) | in float64, rounded to float32 |
| NMS match | `metric >= threshold` | `metric > threshold` |
| Greedy NMM | phase 2 re-checks each member against the grown box and can drop it | every member merges; score is the area-weighted mean |
| Transitive NMM | `fpp.nmm`, as in SAHI 0.14.2 (`recheck_match=True`: 0.14.1) | not available |
| Threshold (drop-in classes and `fpp.sahi.*`) | any finite value | must be in [0, 1] |
| Threshold (`fpp.*`, `merge_tiles`) | in [0, 1] | in [0, 1] |

Ties between equal scores follow SAHI's rule (then x1, y1, x2, y2, input index) in both modes;
supervision itself orders them with an unstable sort, so results agree with supervision when scores
are distinct. Inverted boxes count as zero area. The full rules are in
`docs/semantics.md`.

**Precision.** SAHI decides which boxes match in float32 (the array its postprocess builds), then
grows merged boxes, re-checks members and picks scores and classes from the float64 values stored in
each `ObjectPrediction`. FastPiPo does the same: its SAHI classes pass those float64 values to the
core for phase 2, and `merge_tiles(semantics="sahi")` shifts tiles in float64 as SAHI does and returns
float64 boxes and scores. The results are bit-identical to SAHI's, including the rare member whose
overlap with the grown box is within a float32 rounding of the threshold. Functions that receive only
SAHI's float32 `(N, 6)` array (`fpp.sahi.greedy_nmm/nmm/nms`) compute from those float32 values, so
their merged boxes can differ from SAHI's by float32 rounding of the coordinates (at most a few
1e-5 px on 4,000 px images); keepers, members, classes and scores are still identical. The one place where SAHI
itself is not deterministic across backends remains: on float32 input its numpy and numba backends
can disagree on a pair within a few float32 units of the threshold; FastPiPo follows the numpy
backend there (`docs/semantics.md`).

SAHI 0.14.1's `NMMPostprocess` can drop members that joined a group only through another member; SAHI 0.14.2
(PR #1524, 4 Dec 2026) merges every member. Since v0.18 `fpp.nmm` defaults to the 0.14.2 behavior and
`recheck_match=True` gives 0.14.1. `FastNMMPostprocess` follows whichever behavior the installed SAHI has, and
`fastpipo.sahi.register(nmm_recheck_match=...)` forces one inside `get_sliced_prediction`.

### Reference versions

The goldens run on SAHI 0.14.2, supervision 0.33.1, torch 2.15.0, Ultralytics 8.4.231 and transformers 5.27.0, and in a
second CI job on the previous releases (SAHI 0.14.1, supervision 0.32.3, torch 2.11.0, Ultralytics 8.4.222, transformers
5.26.0). Where a release changed behavior, the native API defaults to the newest rule and keeps the older one:

| Reference change | Newest (default) | Older |
| --- | --- | --- |
| SAHI 0.14.2: NMM merges every member | `recheck_match=False` | `recheck_match=True` |
| supervision 0.33: soft-NMS selects again after every decay | `soft_nms(semantics="supervision")` | `semantics="supervision_0_32"` |
| Ultralytics 8.4.231: `max_det` is 1000 | `decode_yolo`, `decode_end2end`, `merge_tiles(semantics="ultralytics")` | `max_det=300` |

`fastpipo.supervision` reads the installed supervision and uses its rule (with tied scores supervision's own order is unstable, so a result can differ there), and takes `overlap_on=` (and `overlap_metric=` on
`with_soft_nms`) from supervision 0.33. The mask IoU union (supervision 0.33) and the bilinear source index (torch 2.15)
have no option; `docs/semantics.md`, "Reference versions", lists the differences.

## Performance

> **These numbers were measured before v0.17** with the benchmark scripts of that time. The result pages they cite
> (`benchmarks/results/<version>/README.md`) were removed when the suite was rebuilt (v0.17); read them with
> `git show 4feadc5:benchmarks/results/<version>/README.md`. The suite is now `python benchmarks/run.py` (see
> [benchmarks/README.md](benchmarks/README.md): run the CPU `quick` suite on your own machine in about ten minutes, and see
> which benchmark reproduces each number below). Every number is measured again on the final reference versions in v0.19.

Measured on one shared machine (Xeon Gold 5218, single-threaded, GPU0 for the model), against
SAHI 0.14.1 with its numba backend and supervision 0.32.3. Details, setup and caveats: [`benchmarks/results/spike_day2/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/spike_day2/README.md)
and [`benchmarks/results/v0.1/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.1/README.md).

| Measurement | Result |
| --- | --- |
| Greedy NMM postprocess call, drop-in class vs SAHI numba, N ≥ 1,000 | 5.5× to 16.5× |
| End to end, `get_sliced_prediction` replaced by the array path, densest VisDrone image, GPU, imgsz 640, batch 8 | 1.66× |
| Same, 2×2 mosaic (3,161 raw boxes) | 1.51× |
| Same, median-density and 1920×1080 images | 1.11× to 1.18× |
| Same, imgsz 1280, batch 1 | 1.16× to 1.22× |
| SAHI drop-in classes only (no array path), end to end | 1.06× to 1.31× |
| supervision `InferenceSlicer(overlap_filter=NONE)` + `fastpipo.supervision`, vs its own filter, dense images (1,097 to 8,279 boxes), imgsz 640, batch 1 and 8 | 1.5× to 4.2× (8.3× for NMS on a 4×4 mosaic) |
| Same, sparse images (148 and 457 boxes) | 1.01× to 1.47× |

Oriented boxes (v0.3), against supervision 0.32.3's oriented-box filters, `yolo26n-obb` on DOTA
images, imgsz 640, batch 8, threshold 0.5, IoU ([`benchmarks/results/v0.3/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.3/README.md)):

| Measurement | Result |
| --- | --- |
| Core grouping vs supervision's, 6 to 2,989 raw boxes | 27× to 1,720× |
| `with_nms` / `with_nmm` call, 249 to 2,989 raw boxes | NMS 247× to 1,261×, NMM 16× to 41× (the corner merge runs in NumPy) |
| End to end, `InferenceSlicer(overlap_filter=NONE)` + adapter vs its own filter, 4 dense DOTA-v1.0 val images (1,385 to 2,989 boxes, 9 to 78 tiles) | NMS 7.7× to 37.8×, NMM 4.7× to 11.2× (one of the four, `val_P0262`, contains tied confidences, so its NMM output differs from supervision's by tie order) |
| Same, 2 dense val images with 189 and 363 tiles (about 1,400 boxes) | 1.5× to 2.0× |
| Same, sparse DOTA8 images (1 to 37 boxes) | 1.0× to 1.3× |

DOTA images are for academic use only (https://captain-whu.github.io/DOTA/dataset.html); they are used
for benchmarks and not redistributed. Dataset: Xia et al., "DOTA: A Large-Scale Dataset for Object
Detection in Aerial Images", CVPR 2018. One dense image contains tied confidences, where supervision's
unstable sort and FastPiPo's deterministic rule give different NMM output; with the tie broken the
output is bit-identical. These numbers were measured on torch 2.11.0, the newest that runs on the
benchmark machine's driver (see [`benchmarks/results/v0.3/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.3/README.md)).

Soft-NMS and weighted box fusion (v0.4), against ensemble-boxes 1.0.11 and supervision 0.32.3
([`benchmarks/results/v0.4/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.4/README.md); synthetic boxes for the first two rows, 3 models, 500 to
20,000 boxes; the last three rows use `visdrone-yolo26n` on the 8 densest VisDrone val images):

| Measurement | Result |
| --- | --- |
| `fastpipo.ensemble_boxes` vs `ensemble_boxes`: WBF / soft-NMS / NMS | 5× to 20× / 8.5× to 19× / 1.6× to 4× |
| Same: NMW, experimental WBF (up to 5,000 boxes) | 11× to 680× (the reference is quadratic), 1.6× to 10× |
| `fastpipo.supervision` vs supervision: soft-NMS / WBF array functions | 10× to 131× / 34× to 86× (supervision's soft-NMS builds an N×N matrix: several minutes at 20,000 boxes) |
| TTA end to end (original, flip, 1.25× resize), 786 to 1,521 boxes, fusion step 13 to 25 ms vs 1.6 to 2.3 ms | 1.2× to 1.45× |
| `InferenceSlicer(overlap_filter=NONE)` + `with_soft_nms` vs `Detections.with_soft_nms`, 630 to 1,683 raw boxes | 1.4× to 4.8× |
| Same with WBF vs `box_weighted_box_fusion` | 2.7× to 5.3× |

These are single-machine numbers with one small model and 765×1360 images; the end-to-end gain
depends on the box count and on how slow inference is. The speedup is in the post-processing step; it
does not make the model faster.

Rotated and quadrangle fusion and oriented soft-NMS (v0.5), against ensemble-boxes 1.0.11 and
supervision 0.32.3 ([`benchmarks/results/v0.5/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.5/README.md); synthetic boxes for the first three rows,
3 models; the last three rows use `yolo26n-obb` on the 6 densest DOTA-v1.0 val images):

| Measurement | Result |
| --- | --- |
| `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` / `_quadrangle` vs `ensemble_boxes`, 1,000 to 10,000 boxes | 9× to 36× / 20× to 64× |
| `fastpipo.supervision.with_soft_nms` on oriented boxes vs `Detections.with_soft_nms`, 500 to 3,000 boxes | 310× to 690× (supervision builds an N×N matrix and loops over pairs in Python) |
| TTA end to end (original, flip, 1.25× resize), five dense images with 1,880 to 4,181 boxes | rotated 1.9× to 4.2×, quadrangle 3.0× to 10.5× (the fusion alone is 6× to 38× faster; inference is the floor) |
| Same, one large image where whole-image inference finds 276 boxes | 1.0× (rotated), 1.1× (quadrangle) |
| `InferenceSlicer(overlap_filter=NONE)` + `with_soft_nms` vs `Detections.with_soft_nms`, 1,374 to 2,989 raw boxes | 1.5× to 36× (1.5× to 2× where the slicer's own inference takes 0.9 to 1.6 s) |

About half of FastPiPo's fusion time is NumPy (`np.cos`, `np.arctan2` and a BLAS call per join), kept in
NumPy so that the results match the reference bit for bit.

3D and 1D fusion (v0.6), against ensemble-boxes 1.0.11 ([`benchmarks/results/v0.6/README.md`](https://github.com/panyapat-wongdee/fastpipo/blob/4feadc5/benchmarks/results/v0.6/README.md); synthetic boxes for the
first two rows, 3 models; the last rows use public models):

| Measurement | Result |
| --- | --- |
| `weighted_boxes_fusion_3d` / `_1d` (drop-in) vs `ensemble_boxes`, 1,000 to 10,000 boxes | 20× to 246× / 31× to 193×; the native `fpp.weighted_boxes_fusion` 25× to 212× / 41× to 185× |
| 1D end to end: ActionFormer on THUMOS14, 12,000 candidates per video, fused instead of its NMS | 7.9× to 9.4× faster than the ensemble-boxes route (fusion alone 44× to 52×; the model takes 48 to 63 ms) |
| 3D end to end: MONAI lung nodule detection on LUNA16, flip TTA, bundle setting (112 to 292 boxes) | no measurable gain (fusion 5 to 21 ms of 8 to 34 s of inference) |
| Same with a dense setting (1,200 boxes per scan) | the reference's fusion is 358 to 442 ms, 1.0% to 5.4% of the end-to-end time, and FastPiPo's 4.5 to 5 ms; a gain of at most a few percent |

Model scores tie (the 3D detector's fp16 scores do). The drop-in orders equal scores with the reference's own `argsort`
calls and matches it exactly anyway; the native call uses FastPiPo's tie rule and can fuse tied boxes differently, so
the benchmark checks it on a copy with the ties broken where needed (`docs/semantics.md`).

Limits, stated plainly:

- The end-to-end gain is large only for dense images (about 1,000 or more raw boxes per image) with
  fast inference. With slow inference or sparse images it is a few percent.
- On CPU, post-processing is at most 1.5% of the total time, so there is little to gain. FastPiPo is
  not an edge-device accelerator.
- NMS is included for completeness. powerboxes is faster below about 500 boxes; FastPiPo is
  1.3× to 6× faster than powerboxes' `rtree_nms` from 1,000 boxes on these test sets.
- All numbers are single-machine measurements; synthetic sets are not evidence about real data.

## Input rules

Boxes and scores are numeric arrays or lists of numbers (`TypeError` for complex, bool, string and object arrays), an empty
list means no detections, NaN or inf raises `ValueError`, and boolean options such as `class_agnostic` must be `True` or
`False` (`TypeError` otherwise). The drop-ins for SAHI, supervision and ensemble-boxes keep the library's own handling. Details:
[docs/semantics.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/docs/semantics.md).

## API conventions (0.10)

- Every merge function returns a result with `boxes`, `scores`, `class_ids` (`None` when you gave none), `keep` and
  `groups`. In `groups` the keeper is always the first member of its row. `nms` returns a `MergeResult` too (`.keep` is
  the index array). Results compare by identity, not by value.
- Rows: `greedy_nmm` and `nmm` list class buckets by ascending class id, `nms` follows SAHI's `batched_nms` (score
  descending across classes), `soft_nms.keep` is in input order, fusion results are sorted by score.
- One threshold name (`threshold`), always in [0, 1]. `metric=None` and `semantics=None` pick the default of the function
  and of the box shape (greedy NMM and NMM merge on IoS with SAHI semantics, everything else on IoU).
- A wrong Python type raises `TypeError` (`threshold="0.5"`, `metric=3`); a right type with a wrong value raises
  `ValueError`.
- `merge_tiles` takes `tile_counts=` and `tiles=` as keywords; a parameter the method does not use raises `TypeError`.
  `tile_grid` pairs need `order="hw"` or `order="wh"`.
- The package ships `py.typed` and a stub for the extension. The migration table from 0.9 is in `CHANGELOG.md`.

## Testing

```bash
pip install -r requirements-test.txt
pytest tests/python -q                                   # about 17 minutes (one core at a time, Xeon Gold 5218)
cmake -S . -B build -DFASTPIPO_BUILD_TESTS=ON -DFASTPIPO_BUILD_PYTHON=OFF && cmake --build build && ctest --test-dir build
```

The Python tests include golden tests against SAHI 0.14.2 and 0.14.1 (both backends), supervision 0.33.1 and 0.32.3 and
ensemble-boxes 1.0.11, a
test that checks every SAHI code path is exercised, and hypothesis property tests. The C++ tests
use Catch2 and also run under AddressSanitizer and UndefinedBehaviorSanitizer in CI.

## Roadmap

0.3 oriented boxes (done), 0.4 soft-NMS, weighted box fusion and the ensemble-boxes drop-in on horizontal
boxes (done), 0.5 rotated and quadrangle fusion and oriented soft-NMS (done), 0.6 3D and 1D fusion (done), 0.7 preprocessing for every model family (done, unreleased),
0.8 classification and mask post-processing (done, unreleased), 0.9 correctness fixes, CI that runs every golden test, license files in the wheel and documentation fixes (done, unreleased), 0.10 a consistent API before it is frozen, typing included (done, unreleased), 0.11 tested macOS and Windows builds, MSVC, clang-format and clang-tidy in CI, and an installable CMake package (0.3 to 0.17 are released together after 0.19), 0.12 nearest mask resizing, crop windows, `outside=` for `ResizeCrop` and public pairwise IoU/IoS (done, unreleased), 0.13 decoding raw detector outputs (YOLO, YOLO-OBB, end-to-end, DETR, RT-DETR, torchvision heads) and `semantics="torchvision"` for `fpp.nms` (done, unreleased), 0.14 keypoints and pose: OKS NMS, keypoints through the merge functions, YOLO-pose and Keypoint R-CNN decoding (done, unreleased), 0.15 top-down pose (affine crop, SimCC and ViTPose heatmap decoding; done, unreleased), 0.16 tiling that matches Ultralytics (done, unreleased), 0.17 a benchmark suite anyone can run (one command, every dataset and model catalogued with its source and license; done, unreleased), 0.18 newer reference versions (SAHI 0.14.2 and others), 0.19 documentation (API reference, example notebook, benchmark page) and one full measurement, 1.0 upstream work with SAHI and supervision. Design and decisions:
`docs/architecture.md`, `docs/semantics.md`, `docs/decisions.md`.

## Contributing and citing

Bug reports, result mismatches and pull requests are welcome; see [CONTRIBUTING.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/CONTRIBUTING.md).
Security issues: [SECURITY.md](https://github.com/panyapat-wongdee/fastpipo/blob/main/SECURITY.md). To cite FastPiPo, use the "Cite this repository"
button on GitHub ([CITATION.cff](https://github.com/panyapat-wongdee/fastpipo/blob/main/CITATION.cff)).

## License

MIT. Tests and benchmarks run SAHI (MIT), supervision (MIT) and, for end-to-end benchmarks,
Ultralytics (AGPL-3.0) models and code; none of those are part of FastPiPo or committed here.
