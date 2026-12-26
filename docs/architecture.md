# FastPiPo architecture (v0.14)

FastPiPo is a C++17 library with Python bindings for pre- and post-processing of deployed vision models:
merging of tiled detections (NMS, NMM, greedy NMM, soft-NMS, weighted box fusion on HBB, OBB, 1D and 3D boxes),
tile utilities, mask merging and decoding, classification post-processing and fused preprocessing. The C++ core
works on flat arrays; Python adds validation, dtype handling and adapters for SAHI, supervision and ensemble-boxes.

```text
 adapters (lazy imports)         python/fastpipo/sahi.py         Fast{GreedyNMM,NMM,NMS}Postprocess, register()
                                 python/fastpipo/supervision.py  with_nms(), with_nmm(), with_soft_nms(), with_fusion(), array functions
                                 python/fastpipo/ensemble_boxes.py  the six HBB functions, rotated, quadrangle, 3D and 1D WBF (drop-in)
 Python API                      python/fastpipo/_api.py         nms(), greedy_nmm(), nmm(): validation, dtype policy
                                 python/fastpipo/_soft_nms.py, _fusion*.py, _oriented_fusion.py   soft-NMS and fusion
                                 python/fastpipo/_tiles.py, _tiling.py   merge_tiles(), tile_grid(), crop_tiles()
                                 python/fastpipo/_mask_merge.py, _masks.py, _decode.py   masks: merge, resize, decode, paste
                                 python/fastpipo/_resize.py, _normalize.py, _preprocess.py, _meta.py   preprocessing, ImageMeta
                                 python/fastpipo/_classify.py    classification post-processing
                                 python/fastpipo/_keypoints.py   oks_nms(), soft_oks_nms(), keypoint validation and carrying
                                 python/fastpipo/_checks.py, _types.py   shared validators (TypeError / ValueError rule), type aliases
 bindings (nanobind, no logic)   src/bindings/module.cpp         _core.*: argument checks, GIL released (the oriented fusion state is driven per box and holds it, see decisions.md)
 C++ core (no Python types)      src/core/merge.cpp              the shared driver for NMS, NMM and greedy NMM
                                 src/core/soft_nms.cpp, fusion*.cpp, oriented_fusion.cpp   soft-NMS and fusion
                                 src/core/masks.cpp, pack.cpp    mask kernels, the fused preprocessing kernel
                                 src/core/oks_nms.cpp, heatmaps.cpp   OKS NMS and soft OKS NMS, bicubic heatmap upsampling with argmax
                                 src/core/checks.hpp             precondition checks (std::invalid_argument): every entry point that takes an order, a rank or index lists checks them
                                 include/fastpipo/algorithms/    phase 1 per method
                                 include/fastpipo/geometry/      HBB and OBB metrics, polygon clipping
                                 include/fastpipo/spatial/       the grid, the envelope index
                                 include/fastpipo/masks/, preprocess/   crops, bilinear, decode; pack
```

## Layers

- **Core** (`include/`, `src/core/`). Namespace `fastpipo`. No Python or nanobind headers. Geometry
  (`HbbGeometry<T>`, `ObbGeometry<T>`) is separate from the algorithms. `merge<Geometry, T>()` is
  instantiated for both geometries, float and double. `ObbGeometry` stores corners (stride 8), the
  float32 local polygons and the float64 areas, exposes the corner envelopes to the grid, and
  implements supervision's polygon overlap (`metric_sv`). Its operand order is part of the contract:
  clipping is not bit-symmetric, so NMS passes (higher-ranked box, lower-ranked box) and greedy NMM
  passes (candidate, keeper). The area-ratio filter of the HBB path is off for OBB.
- **Bindings** (`src/bindings/module.cpp`). One templated function per dtype turns arrays into
  pointers, releases the GIL, and returns the result vectors as NumPy arrays without copying.
- **Oriented boxes** (`_obb.py`). The core only finds the groups. The merged corners, their envelope
  and the weighted score of every multi-member group are computed in NumPy with the same calls and
  shapes as supervision's `_merge_detection_group`, because `np.arctan2` and small matmuls differ
  from libm and from hand-written multiply-adds in the last bits. The loop runs once per group with
  members.
- **Result layout** (`_result.py`, `_api.py`). The core lists, for each keeper, only the other members of its group.
  `with_keeper` builds the public `Groups` (keeper first, flagged merged) where results are created (`_run_core`,
  `_run_core_obb`, `_mask_merge`); every consumer (`_obb.merge_groups`, `sahi.py`, `supervision.py`, `_tiles.py`) reads that
  layout. `nms` rows are ordered by `_nms_order` for both semantics. Typing: `py.typed` and the `_core.pyi` stub that
  `nanobind_add_stub` generates at build time ship in the wheel.
- **Python API** (`_api.py`, `_tiles.py`). Validates shapes, dtypes and options, converts inputs
  only when needed (float32/float64 C-contiguous arrays are used as they are), and maps option names
  to codes. `merge_tiles` does the SAHI preprocessing (clamp, drop empty boxes, add tile offsets)
  in NumPy and then calls the same core function.
- **Tiling** (`_tiling.py`). Pure Python and NumPy, no C++. `tile_grid` ports SAHI's `get_slice_bboxes`
  (with its automatic resolution rule) and supervision's `_generate_offset` and returns a frozen
  `Tiles`; `crop_tiles` slices views; `merge_tiles` accepts a `Tiles` and takes offsets, semantics
  and `image_shape` from it. Imports neither SAHI nor supervision.
- **Adapters** (`sahi.py`, `supervision.py`). They import SAHI and supervision only when called.
  The SAHI classes build `ObjectPrediction` objects for output boxes only. The supervision
  functions delegate to supervision whenever the input is outside what the core reproduces.

## Thread pool (v0.21)

One process-wide pool of `std::thread` workers (`include/fastpipo/detail/parallel.hpp`, `src/core/parallel.cpp`),
created on the first section that needs more than one thread and leaked on purpose (never joined from a static
destructor, where the Windows loader lock would deadlock). Every parallel section goes through `detail::parallel_for`
or `detail::parallel_chunks`:

- **Inline** when the range is below twice its `min_items`, when the count is 1, inside another section (nesting), or
  when another call holds the pool (the busy-pool rule: concurrent calls never wait for each other and the threads never
  multiply).
- **Chunks** are contiguous and fixed by `(n, min_items, threads)` only; at most four per thread, claimed from a shared
  counter. The exception of the lowest failing chunk is rethrown on the caller after every chunk finished.
- **Results never depend on the thread count.** A section writes only to disjoint, pre-sized outputs or to one part per
  chunk or bucket; order-dependent results (CSR groups, output rows, candidate lists, sums) are joined in chunk or
  bucket order on the calling thread. Every sum keeps its serial order inside one chunk. The ordered sweeps (the keeper
  sweep of greedy NMM, NMM and NMS, the heaps of soft-NMS and OKS soft-NMS, the clustering of WBF) stay serial per class
  bucket; buckets, images and independent rows run at once (`src/core/parallel_buckets.hpp`).
- **Thresholds** are per section, found by measurement: the merge driver from 12,000 boxes per call (16,384
  per bucket inside one bucket), the soft-NMS and fusion drivers from 12,000 boxes, the mask decoders from 2^20 output
  pixels per chunk, the score scans from 2^20 values. The pack kernel of `Preprocessor` stays serial (memory-bound: its row
  chunks were not faster on threads); `Preprocessor(workers=N)` parallelizes across images.
- **Idle workers** spin 50 µs, then `std::this_thread::yield()` until 200 ms after their last section, then block on
  a condition variable (`FASTPIPO_POOL_POLL_US` at build time). A woken worker on a clocked-down core made the next
  section slower; polling keeps the cores awake for calls that come back to back. A section after a longer pause still
  wakes sleeping workers (`docs/guide/threads.md`, "The first call after a pause").
- **Count.** `get_num_threads()` returns an explicit setting, or the default from a provider the bindings install
  (`python/fastpipo/_threads.py`: `FASTPIPO_NUM_THREADS`, otherwise 1); without one, 1. Threads are opt-in
  (`docs/decisions.md`, 13 Dec 2026). The default is resolved once per process. After `fork`
  the child resolves it again and builds a new pool (the parent's workers do not exist there); the provider is a function pointer in an atomic,
  so the child always reads a valid one.

## Soft-NMS and fusion (v0.4)

These do not use `merge()`. Each has a C++ part for pair search and sequential loops, and a NumPy part for everything whose bits depend on NumPy.

| Piece | Where |
| --- | --- |
| Pair lists: supervision metric rounded to float32, ensemble-boxes IoU in float64 (`sv_overlap_pairs`, `eb_overlap_pairs`) | `src/core/soft_nms.cpp` |
| supervision decay sum `S_j` in rank order (`sv_decay_sum`); `exp` and the product in NumPy | `soft_nms.cpp`, `_soft_nms.py` (`_sv_decayed`) |
| supervision 0.33 soft-NMS: lazy max-heap that selects the highest current score again after every decay (`sv_reselect`, ties by sorted position); `exp` of each pair in NumPy | `soft_nms.cpp` (v0.24: one heap per group of connected boxes), `_soft_nms.py` (`_sv_reselect`, `_sv_reselect_obb`), `_mask_merge.py` (`run_soft_nms`) |
| Which supervision release is installed, and where its helpers live (`overlap.*` from 0.33, `utils.iou_and_nms` in 0.32.3) | `python/fastpipo/_sv_compat.py`, used by `supervision.py` only |
| ensemble-boxes selection loop (`soft_select`: indexed heap, swap layout, scan fallback); pair weights in NumPy | `soft_nms.cpp`, `_soft_nms.py` (`_eb_soft_arrays`) |
| ensemble-boxes NMS typing (`eb_nms`, float32 areas and differences widened to float64) | `soft_nms.cpp` |
| supervision WBF (`sv_wbf`: stable visit order, `frexp`/`ldexp` weights, offsets from the cluster origin), oriented boxes and masks (`sv_wbf_oriented`, `sv_wbf_masks`): one clustering loop, three geometries | `src/core/sv_fusion.cpp`; the exact path in `_fusion_exact.py` |
| ensemble-boxes WBF and NMW clustering and float32 fused rows (`eb_fuse`) | `fusion.cpp` |
| Moving-box candidate search | `include/fastpipo/spatial/envelope_index.hpp` |
| Experimental WBF neighbors (`seed_neighbors`) and, since v0.25, fused rows (`seed_fuse`); the sets in Python, and the fused rows too where NumPy would warn | `fusion.cpp`, `_fusion.py` (`_eb_seed`) |
| Row steps of a fusion call (v0.25): class codes in first-seen order, groups in another order, the check that no row needs a repair, the head of a stable descending sort | `include/fastpipo/algorithms/row_tools.hpp`, `src/core/row_tools.cpp` |
| `conf_type` rescale, class codes, final ordering | `_fusion.py` |
| ensemble-boxes input handling (prefilter, swap, clamp, zero-area skip, weights) | `python/fastpipo/ensemble_boxes.py` |

`EnvelopeIndex` is a dynamic multi-level grid over cluster envelopes. The envelope of a cluster is the union of every box it has held and its fused box, so it only grows, and a re-insertion happens only when its cell range or level changes. A query returns every cluster whose envelope shares positive area with the box, a superset of the clusters a fused box can match with an overlap above a non-negative threshold. Identical boxes never move the fused box, so 5,000 duplicates stay one cluster in one cell.

Exactness rests on three measured facts ([`benchmarks/results/v0.4_step0/`](https://github.com/panyapat-wongdee/fastpipo/tree/4feadc5/benchmarks/results/v0.4_step0/)): `np.exp` of a slice equals the same elements of a whole-array call, NumPy sums reduce in a fixed order that the C++ loops follow, and the float32-by-float64 division follows the installed NumPy version (a flag set at import).

## Oriented soft-NMS and fusion (v0.5)

| Piece | Where |
| --- | --- |
| Oriented soft-NMS: pair list with `ObbGeometry::metric_sv` in float64 (`sv_obb_overlap_pairs`, the earlier-ranked box is the clipping subject), decay sum in float64 (`sv_decay_sum<double>`); `exp` in NumPy | `src/core/soft_nms.cpp`, `_soft_nms.py` (`_sv_decayed_obb`) |
| ensemble-boxes polygon rule: determinant-form Sutherland-Hodgman, shoelace area, rotated and quadrangle IoU (not `ObbGeometry`: another arithmetic) | `include/fastpipo/geometry/eb_polygon.hpp` |
| Stepwise fusion state: reference prefilter, candidate search (`EnvelopeIndex` over circle or box envelopes), IoU, member sums, float32 rounding of fused rows, cyclic shift of quadrangles | `include/fastpipo/algorithms/oriented_fusion.hpp`, `src/core/oriented_fusion.cpp` |
| The per-box loop (stepwise, or with deferred corners since v0.20) and every NumPy call between the C++ steps (alignment, `rotated_box_corners`, `order_quadrangle`, `np.hypot`), batched per-input precompute with a first-use equality check | `python/fastpipo/_oriented_fusion.py` |
| Prefilters (clamp, normalize, zero-area skip, warnings), weights, public functions | `python/fastpipo/ensemble_boxes.py` |

The fusion state is driven one row at a time (`step`, `join_rotated` or `join_quad`, `set_geometry`) because the reference's `np.cos`, `np.sin`, `np.log`, `np.arctan2` and a BLAS `dot` sit between the steps and differ from libm and from fused multiply-adds in the last bits. Measured ([`benchmarks/results/v0.5/`](https://github.com/panyapat-wongdee/fastpipo/tree/4feadc5/benchmarks/results/v0.5/)): about half of the FastPiPo time at 10,000 boxes is these NumPy calls.

Since v0.20 the loop defers that NumPy work (`step_deferred`, used when every weighted score is positive and every row
finite). The alignment only chooses between two parametrizations by comparing two sums of logs, so C++ makes the
choice with libm's `log` when the sums differ by more than `1e-12` relative (far beyond an ulp of either log) and
leaves closer calls to NumPy. The fused corners are needed only when a later step could match the cluster: its centre
(and, during the wait, its radius with a `1e-9` margin) or its box (quadrangles) is known exactly in C++, so a step that
might match a cluster with outdated corners stops, Python computes the corners of every waiting cluster in one batched
call (`rotated_corners_batched`, `order_quadrangle_batched`, both checked against the per-box calls at first use), and
the step runs again. Quadrangle orders are decided in C++ with `atan2` unless two vertex angles are within `1e-12`
relative (the output values are the input values, only their order depends on `atan2`). The result equals the stepwise
loop (`tests/python/test_oriented_deferred.py`, `tests/cpp/test_oriented_fusion.cpp`).

Exactness rests on probes ([`benchmarks/results/v0.5_step0/`](https://github.com/panyapat-wongdee/fastpipo/tree/4feadc5/benchmarks/results/v0.5_step0/), also run in CI): batched `np.matmul` equals the reference's `dot`; `np.sum` of 8 values adds `((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7))`; Python's `%` is floored with a `+0.0` zero remainder; supervision's oriented IoU matrix takes the earlier-ranked box as subject.

## 3D and 1D fusion (v0.6)

| Piece | Where |
| --- | --- |
| `eb_fuse_1d`: float64 cluster table, IoU `inter / ((la + lb) - inter)`, first-maximum `argmax` (a NaN wins), label mismatch IoU -1; interval index over `[x1, 0, x2, 1]` envelopes | `include/fastpipo/algorithms/fusion_nd.hpp`, `src/core/fusion_nd.cpp` |
| `eb_fuse_3d`: numba IoU (float32 volume of a joined cluster, NaN cluster gives 0), strict `>` match, x-y envelope index | same files |
| Visit order, scalar rescale in the row's dtype, replay of the zero-confidence divide warnings, final sort, native entry point | `python/fastpipo/_fusion_nd.py` |
| Vectorized prefilters (swap, clamp, zero-size skip, warnings in the reference's order) and the two drop-in functions | `python/fastpipo/ensemble_boxes.py` (`_prefilter_axes`) |
| Dispatch on `(N, 2)` and `(N, 2, 3)`, `semantics=None` | `python/fastpipo/_fusion.py` (`weighted_boxes_fusion`) |

One C++ call per function clusters every label (the v0.4 design: neither reference uses a transcendental function or BLAS, so nothing has to stay in NumPy between the steps). The v0.4 `eb_fuse` is not touched. The exact rules and the probes behind them are in `docs/semantics.md` ("v0.6 reference rules") and [`benchmarks/results/v0.6_step0/`](https://github.com/panyapat-wongdee/fastpipo/tree/4feadc5/benchmarks/results/v0.6_step0/).

## Classification and masks (v0.8)

| Piece | Where |
| --- | --- |
| `classify`: activation in NumPy, stable top-k (v0.24: a partition, with a full sort only for rows tied at the cut), `MultiLabel` CSR | `python/fastpipo/_classify.py` |
| `CropMasks`, dense <-> crops, validation of `masks=` input (`_as_crops`) | `python/fastpipo/_masks.py`, `include/fastpipo/masks/crops.hpp` |
| Bilinear kernel (torch's float32 formula with `std::fma`), axis tables; nearest rules as a degenerate axis (`nearest_axis`, v0.12) | `include/fastpipo/masks/bilinear.hpp` |
| Decode pipelines: optional upsample, window cut, resize (bilinear or nearest), placement in a larger canvas with a fill (`outside=`), then argmax or threshold, box-limited output, one-window-per-mask crops (`decode_threshold_crops`), paste. Since v0.24 bounds on the source map decide what is resized at all: the window of a mask, and per block of the image the classes that can win the argmax | `include/fastpipo/masks/decode.hpp` |
| Mask overlap (supervision's count and quotient types), `cross_overlaps` for `fpp.mask_iou`, transitive merge with union crops | `include/fastpipo/masks/overlap.hpp` |
| All of the above compiled at `-O3` (nanobind builds the module at `-Os`) | `src/core/masks.cpp` |
| Geometry from `ImageMeta` (valid region, upsample factor of `masks_from_prototypes`), box expansion of `paste_masks`, chunking | `python/fastpipo/_decode.py` |
| `fpp.box_iou` and `fpp.mask_iou`: validation, dtype policy, `out=`, dispatch to the geometry kernels | `python/fastpipo/_pairwise.py` |
| NMS, greedy NMM and soft-NMS on masks: candidate pairs from the crops' tight rectangles, selection, merged rows | `python/fastpipo/_mask_merge.py` |
| `merge_tiles(masks=)`: shift and clip every tile's crops, then the mask functions | `python/fastpipo/_tiles.py` |

Every mask set is a `CropMasks` inside; dense input is converted on entry and back on output. Candidate pairs come from the tight
rectangles of the masks, never from the boxes, so a mask that spills past its box suppresses and merges as in supervision. The
`exp` of soft-NMS and the merged score (`np.dot`) stay in NumPy, as for boxes. SAHI masks are not decided here: the drop-in
classes call SAHI's own `merge_object_prediction_pair` for the groups FastPiPo finds.

## Decoding raw detector outputs (v0.13)

| Piece | Where |
| --- | --- |
| torchvision's NMS kernel (stable score order, unclamped areas, `double(IoU) > threshold`), keeper of every suppressed row; v0.24: a kept box is compared only with the boxes of a grid that can touch it (512 rows and more) or with every later row of its strip, in a vectorized loop, and `tv_nms_by_class` runs every class in one call; instantiated for float and double in a core `.cpp` because nanobind builds the module at `-Os`, which keeps the vectorizable loop scalar (2.5x slower) | `include/fastpipo/algorithms/tv_nms.hpp`, `src/core/tv_nms.cpp` |
| `batched_nms` (coordinate trick up to 1,000 boxes, per-class loop above), groups of a torchvision NMS, `max_det` cut | `python/fastpipo/_api.py` (`_tv_batched`, `_tv_groups`, `nms`) |
| Score scans in the raw layout: best class or every class above the threshold of a channel-major `(C, A)` block (running maximum over class rows in cache-sized chunks, then a look at the few candidates), and activation + threshold + top-k of a `(rows, classes)` matrix (sigmoid with a logit prefilter, `sqrt(sigmoid * sigmoid)` for FCOS), and the chunked exponent-bit check for NaN and inf that every raw input goes through (`all_finite`) | `include/fastpipo/decode/scores.hpp`, `src/core/scores.cpp` |
| Pairs of points closer than the sum of their reaches (`near_pairs`): the rotated NMS computes probiou in NumPy for these pairs only (v0.24) | `include/fastpipo/algorithms/near_pairs.hpp`, `src/core/near_pairs.cpp`, `python/fastpipo/_decode_detect.py` (`_probiou_reach`, `_fast_nms`) |
| `DetectionResult`; YOLO, end-to-end, probiou NMS, DETR, `meta=` mapping (`scale_boxes(xywh=True)` rule for xywhr) | `python/fastpipo/_result.py`, `python/fastpipo/_decode_detect.py` |
| Anchors and default boxes, float32 in torchvision's operation order | `python/fastpipo/_anchors.py` |
| Box coders (`BoxCoder`, `BoxLinearCoder`), clipping, `remove_small_boxes`, `resize_boxes`, per-level and per-class selection of Faster R-CNN, RetinaNet, FCOS and SSD | `python/fastpipo/_decode_torchvision.py` |

C++ scans the raw tensors where they are large and returns only candidates; NumPy runs everything on the candidate rows in the
reference's float32 operation order (`+ - * /`, `sqrt` and `exp` of NumPy). The softmax of DETR, SSD and Faster R-CNN is NumPy's, on the rows that can pass the threshold (v0.24);
the sigmoid of the dense heads is `1 / (1 + exp(-x))` in C++. Neither activation is bit-exact with torch (docs/semantics.md
gives the measured bound), so the tests compare scores within it and count near-ties as ambiguous.

## Keypoints and pose (v0.14)

| Piece | Where |
| --- | --- |
| OKS of two instances (mmpose `oks_iou`: float32 or float64 squares, float64 division, NumPy's pairwise sum, float32 storage), greedy OKS NMS (`<=` against `float32(threshold)`, processing order given by the caller) and soft OKS NMS (float32 Gaussian, re-sort at every step). The merge driver is not used: the loops are mmpose's O(N^2) loops in mmpose's order. Since v0.24 `oks_nms` skips pairs whose distance bounds their OKS below the threshold. Instantiated for float and double in a core `.cpp` (nanobind builds the module at `-Os`) | `include/fastpipo/algorithms/oks_nms.hpp`, `src/core/oks_nms.cpp` |
| Bicubic upsampling of a ROI's heatmaps fused with the argmax: torch's CPU float32 kernel written with `std::fma` at the steps its compiled kernel fuses, width pass then height pass, only the `h x out_w` intermediate kept; since v0.24 AVX2 + FMA rows, and rows whose upper bound is below a value already reached are skipped; tested against the baseline loop | `include/fastpipo/decode/heatmaps.hpp`, `src/core/heatmaps.cpp` |
| Keypoint arrays `(N, K, D)`: validation and dtype rule, extent boxes and areas, processing order, groups, `fpp.oks_nms`, `fpp.soft_oks_nms` | `python/fastpipo/_keypoints.py` |
| `keypoints=` of `nms`, `greedy_nmm`, `soft_nms` (rows picked by the result's `keep`), `merge_tiles(keypoints=, metric="oks")` (the tile shift and the call into the OKS functions) | `python/fastpipo/_api.py`, `_soft_nms.py`, `_tiles.py` |
| `ImageMeta` / `BatchMeta` `points_to_original` and `points_to_input`; `keypoint_shape=` of `decode_yolo` and `decode_end2end`; `decode_keypoint_rcnn` | `python/fastpipo/_meta.py`, `_decode_detect.py`, `_decode_torchvision.py` |
| `key_points_with_nms` (supervision's box rule) and `key_points_with_oks_nms` | `python/fastpipo/supervision.py` |

The merge driver and its goldens are untouched: keypoints are carried by the functions that already exist and decided by OKS only
in the two OKS functions. NumPy runs the box and point mapping; C++ runs the two O(N^2) and per-pixel kernels. mmpose 1.3.2 is the
reference, loaded from its pinned wheel in the tests only.

## Top-down pose and RTMO (v0.15)

| Piece | Where |
| --- | --- |
| Crop geometry of both references (rtmlib `bbox_xyxy2cs` / `top_down_affine`, transformers `box_to_center_and_scale` / `get_warp_matrix`) run with the references' operand types (transformers per box, rtmlib on all boxes with one `cv2.getAffineTransform` each since v0.24); `TopDownMeta`; `top_down_crop` (lazy `cv2.warpAffine`, the transformers out-of-image mask) | `python/fastpipo/_top_down.py` |
| `row_argmax` (first maximum per row: SimCC axes, flattened heatmaps) and `gaussian_reflect` (scipy's reflect-mode Gaussian, centre tap then pairs from the outermost, float64 accumulation, float32 storage per axis; 16 columns at a time with AVX2 since v0.24; `gaussian_reflect_at` computes chosen pixels only, for the DARK refinement of `decode_vitpose`) | `include/fastpipo/decode/pose.hpp`, `src/core/pose.cpp` |
| `flip_average` (v0.25): mirror, joint exchange, shift, mean and NaN / inf check in one pass | `src/core/pose.cpp` |
| `decode_simcc`, `decode_simcc_3d`, `average_flipped_heatmaps`, `average_flipped_simcc`, `decode_vitpose` (the DARK step runs per box with the references' NumPy calls and shapes) | `python/fastpipo/_top_down.py` |
| rtmlib's NMS (`+ 1` areas, `ovr <= threshold` in T; v0.24: a grid of the boxes grown by one pixel from 256 rows) and `decode_rtmo` | `include/fastpipo/algorithms/rtmlib_nms.hpp`, `src/core/rtmlib_nms.cpp`, `python/fastpipo/_decode_detect.py` |
| `Normalize(arithmetic="float64")`: a float64 uint8 table in `pack` (`PackParams::f64_arith`) | `include/fastpipo/preprocess/pack.hpp` |

C++ does the exact comparisons and loops; NumPy runs the DARK linear algebra, `np.log`, `np.linalg.inv` and the coordinate maps with the
references' expressions (bit-exactness, as in v0.5). rtmlib and transformers are never imported by the package; the tests load rtmlib from its pinned wheel.

## Ultralytics tiling (v0.16)

| Piece | Where |
| --- | --- |
| `tile_grid(semantics="ultralytics")`: starts `range(0, max(n - t, 0), max(1, round(t * (1 - overlap))))` plus the last start | `python/fastpipo/_tiling.py` |
| `tile_fragments` (candidate and fragment test of the merge, float32 comparisons) and `lone_fragments` (coverage of a cut box by the kept boxes, NaN-propagating min and max) | `include/fastpipo/algorithms/tile_fragments.hpp`, `src/core/tile_fragments.cpp` |
| The merge: shift, extents, class offset, the two NMS passes (`tv_nms` for xyxy, the probiou `fast_nms` of v0.13 for xywhr), keypoints and `CropMasks`; `merge_tile_maps` (semantic and depth maps; kernels since v0.24, NumPy for float16 blends) | `python/fastpipo/_ultra_tiles.py`, dispatched from `merge_tiles` in `_tiles.py`; `src/core/tile_maps.cpp` |
| Test shim (not in the package): `register()`, `unregister()`, `merge_tiles_payloads` put the merge behind Ultralytics' payload format for the goldens | `benchmarks/harness/ultralytics_shim.py` |

C++ does the two exact N x T tests (the reference broadcasts them; they dominate only when many boxes are cut by a window edge); NMS reuses the v0.13 kernels. There is no adapter in the package: the shim lets the goldens replace `ultralytics.utils.ops.merge_tiles` (the function `Results.merge_tiles`, the validator and `_loose` call) to compare through the real paths. torch and ultralytics are never imported by the package.

## Preprocessing (v0.7)

| Piece | Where |
| --- | --- |
| `pack<In, Out>`: one pass that writes a resized HWC image into its slot of the batch, with channel selection, `(x / divisor - mean) / std` in float32, optional quantize, pad fill, NCHW or NHWC; `float_to_half` | `include/fastpipo/preprocess/pack.hpp` |
| Twelve instantiations of `pack` (compiled with the library's `-O3`) | `src/core/pack.cpp` |
| Twelve bindings `_core.pack_<u8,u16,f32>_<f32,f16,u8,i8>`, GIL released | `src/bindings/module.cpp` |
| Geometry of each resize mode (sizes, crop, pads) and the lazy `cv2.resize` | `python/fastpipo/_resize.py` |
| `Normalize`, presets, per-image statistics, `Quantize` | `python/fastpipo/_normalize.py` |
| `ImageMeta`, `BatchMeta`: box mapping both ways, `to_dict` / `from_dict` | `python/fastpipo/_meta.py` |
| `Preprocessor`: validation, batch padding, per-image constants, the call into the kernel | `python/fastpipo/_preprocess.py` |

Python computes what is per image and cheap (geometry, constants, pad values, metadata) and calls cv2 for the resize; the C++ kernel does the per-pixel work. cv2 is imported only when a mode actually resizes, so the kernel and `resize=None` work without it. The kernel's float32 operation order is part of the contract (`docs/semantics.md`, "v0.7 preprocessing rules"). `pack` is instantiated in `src/core/pack.cpp` (`-O3`); uint8 input uses a lookup table, other input runs chunked loops with an AVX2 + F16C copy chosen at run time on x86-64 (GCC, clang and MSVC; `include/fastpipo/detail/cpu.hpp` holds the one CPU check, `decode_cpuid` is a pure function that the C++ tests drive with fake CPUID values, and the OS must save YMM state). MSVC has no per-function target attribute and no `/arch` flag is used, so its AVX2 code is intrinsics in functions that run only after the check; the mask resize uses the row kernels of `src/core/bilinear_avx2.hpp` on every x86-64 compiler, which give the same bits as the baseline loops (C++ tests compare them). `Preprocessor(workers=N)` runs the per-image steps on a Python thread pool; the pack kernel itself stays serial in v0.21 (row chunks on the C++ pool measured 0.66× to 1.01×).

## Algorithm structure

`merge()` (in `src/core/merge.cpp`) does the following for every call.

1. **Buckets.** Stable grouping by class id in ascending order, or one bucket when class-agnostic or
   when no class ids are given.
2. **Rank.** Within a bucket, sort by score descending, then x1, y1, x2, y2 ascending, then input
   index ascending (OBB uses the corner envelope in place of x1, y1, x2, y2). Boxes, scores and
   classes are copied into rank order.
3. **Candidates.** For each box p, the later boxes q > p that can overlap it: the grid for buckets of
   64 or more boxes (when a match needs a positive intersection), brute force otherwise.
4. **Phase 1.** Decides which boxes belong to which keeper, per method:
   - NMS and greedy NMM (`greedy_nmm_phase1`): each unsuppressed box in rank order takes all later
     unsuppressed boxes that match it. NMS calls the taken boxes "suppressed".
   - NMM (`nmm_phase1`): a box not yet assigned becomes a keeper; every box visited claims the
     unassigned later boxes it matches and dominates (lower score, or an exact duplicate).
5. **Phase 2.** Turns groups into output rows (see the table below).
6. **Output order.** Greedy NMM and NMM: buckets ascending, keepers in rank order. NMS with sahi
   semantics: stable sort of all keepers by score descending (as `batched_nms`). NMS with
   supervision semantics: ascending input index.

The result is a `MergeResult`: merged boxes, scores and class ids, the input index of each keeper
(`keep`), and the phase 1 groups as CSR arrays (`indptr`, `indices`, `merged`).

## Where each semantics rule lives

| Rule | Location |
| --- | --- |
| Metric in the input dtype (sahi phase 1) | `HbbGeometry::metric` (`geometry/hbb.hpp`) |
| Metric in double, rounded to float (supervision) | `HbbGeometry::metric_sv` |
| Phase 2 metric in double, NaN on a zero denominator (sahi) | `HbbGeometry::metric64` |
| Match decision per method and semantics | the `matches` lambdas in `process_bucket` |
| sahi phase 2: re-check against the grown box, drop on no match (only the older rules, `rechecks_members`; SAHI 0.16.0 merges every member); float64 values from `Phase2Input` when given | `sahi_phase2` |
| Float64 phase 2 inputs (SAHI `ObjectPrediction` values) | `merge_tiles` in `_tiles.py`, `_FastPostprocess.__call__` in `sahi.py` |
| supervision phase 2: union, area-weighted score, no re-check | `supervision_phase2` |
| NMS output rows | `nms_phase2` and the ordering step at the end of `merge()` |
| NMM dominance and claim order | `claims` lambda in `process_bucket`, `nmm_phase1` |
| Threshold range check for supervision | `_check_options` in `_api.py` |
| Clamp and filter before the shift (sahi); shift with NumPy promotion and no clamp (supervision) | `merge_tiles` in `_tiles.py` |
| Following the installed SAHI's merge rule | `installed_semantics` in `sahi.py` |

The exact rules, with the observed behavior of the references, are in
`docs/semantics.md`.

## The grid

`UniformGrid` (`include/fastpipo/spatial/grid.hpp`) returns, for each box p, a superset of the
later boxes with positive overlap. It is exact because the caller evaluates the real metric on every
candidate and the grid never misses an overlapping pair.

- Only boxes with positive width and height are indexed.
- Level 0 has cells of the median box size, grown until there are at most 4m cells. Each further
  level has cells 4 times larger, up to one cell covering everything.
- A box is stored at the finest level where it covers at most 36 cells, in CSR arrays (counting
  pass, prefix sum, fill in ascending position order).
- A query visits, at every non-empty level, the cells its own box covers. If two boxes share an
  interior point, the cell holding that point at the second box's level lies in both cell ranges at
  that level, so the pair is found. A stamp array removes duplicates.
- For IoU with threshold t > 0, a pair needs `min(area) / max(area) >= t`. The grid keeps each
  level's minimum and maximum box area and skips levels that cannot hold a match; the driver also
  drops candidates whose area ratio is clearly too small. This only removes pairs that cannot match.

Tests compare the grid with brute force for every method and semantics (`tests/python/property/`,
`tests/cpp/test_grid.cpp`).

## Tests

- `tests/python/test_*.py`: hand-checked cases and validation, without reference libraries.
- `tests/python/typed_user_code.py`: calls from user code that must run (`test_typing.py`) and pass mypy (the `lint` job).
- `tests/python/golden/`: bit-level comparison with SAHI 0.18.0, 0.15.0 and 0.14.1 (numpy and numba backends), supervision 0.34.2 and 0.32.3 (`versions.py` says which rule the installed one has; the `golden-legacy` job runs the older pins),
  ensemble-boxes 1.0.11, torchvision, Ultralytics, torch and transformers (the last four need the model runtimes of
  `requirements-ml.txt`), including a test that fails when a SAHI code path is never exercised.
- `tests/python/property/`: grid against brute force, and hypothesis invariants.
- `tests/cpp/`: Catch2 tests, built with `-DFASTPIPO_BUILD_TESTS=ON` and run under ASan and UBSan in CI.
- `FASTPIPO_REQUIRE_REFERENCES` (`tests/python/conftest.py`): a comma-separated list of module names, or `all`.
  A skipped import of one of them fails the test, so CI cannot pass with a reference library missing.

## Source layout

The per-file map of the repository (moved from the Kiro steering file `structure.md` in v0.20; `AGENTS.md` keeps the
directory level). Update it when files are added, moved or removed.

```text
fastpipo/
├── AGENTS.md                   # instructions for every coding agent (< 32 KiB); CLAUDE.md imports it
├── CLAUDE.md                   # `@AGENTS.md` (Claude Code)
├── specs/                      # one directory per version (design.md, tasks.md or requirements.md); moved from the Kiro directory in v0.20
├── CMakeLists.txt              # target fastpipo / alias fastpipo::fastpipo; options FASTPIPO_BUILD_TESTS, FASTPIPO_BUILD_PYTHON
├── pyproject.toml              # scikit-build-core config (version 0.25.0)
├── requirements-build.txt      # pinned build tools (scikit-build-core, nanobind, cmake, ninja); PIP_CONSTRAINT points here
├── requirements-test.txt       # pytest, hypothesis, sahi==0.18.0, supervision==0.34.2, ensemble-boxes==1.0.11, numba, shapely, opencv-python
├── requirements-docs.txt      # v0.19: mkdocs, mkdocs-material, mkdocs-jupyter (exact pins)
├── mkdocs.yml                  # v0.19: the site, docs_dir docs/, hooks tools/mkdocs_hooks.py
├── requirements-lint.txt       # pinned clang-format, clang-tidy, mypy (the `lint` job)
├── requirements-cov.txt        # v0.22: pytest-cov and coverage for the line-coverage report of one `test` job (no gate)
├── requirements-ml.txt         # CPU torch 2.16.0, torchvision, ultralytics, transformers for the golden tests that need a model runtime
├── requirements-legacy.txt     # v0.18: the previous pins (SAHI 0.14.1, supervision 0.32.3, torch 2.11.0, Ultralytics 8.4.222, transformers 5.26.0) for the `golden-legacy` job
├── requirements-rtmlib.txt     # v0.15: the rtmlib 0.0.16 wheel with its sha256; only downloaded (FASTPIPO_RTMLIB_WHEEL), never installed
├── requirements-mmpose.txt     # v0.14: the mmpose 1.3.2 wheel with its sha256; only downloaded (FASTPIPO_MMPOSE_WHEEL), never installed
├── requirements-bench.txt      # benchmark dependencies (ultralytics, torch, torchvision, powerboxes, ...)
├── CHANGELOG.md
├── CITATION.cff, CODE_OF_CONDUCT.md, CONTRIBUTING.md, SECURITY.md, README.md, LICENSE
├── LICENSES/                   # third-party license texts (nanobind, robin-map, supervision, ensemble-boxes); shipped in the wheel and the sdist
├── secret/                    # ignored: private files, never committed
├── .clang-format               # applied to include/, src/ and tests/cpp/; checked by the `lint` job
├── .clang-tidy                 # bugprone, performance, clang-analyzer, portability (exclusions explained in the file); src/bindings/.clang-tidy relaxes by-value ndarray parameters
├── .git-blame-ignore-revs      # the formatting commits
├── cmake/fastpipoConfig.cmake.in  # template of the installed CMake package (`find_package(fastpipo)`)
├── .github/
│   ├── workflows/ci.yml        # v0.22: changes (tools/ci_changes.py decides which jobs do work; pytest-xdist everywhere, wallclock guards serially), test (v0.24: py3.11 x numpy 1.26, py3.11 to 3.15 x numpy 2.x below 2.6; line coverage on py3.12), test-arm (also C++ tests), test-platform (Windows py3.12 numpy 2.x, py3.11 numpy 1.26, macOS arm64; also C++ tests; Windows runs bench_simd.py), wheel-platform (cp312 abi3 wheel per new platform), lint (clang-format, clang-tidy, mypy), cpp-sanitizers (ASan + UBSan and v0.21 TSan, RelWithDebInfo; v0.22: the Debug leg dropped; only on C++ or build changes), golden-ml (CPU model runtimes; v0.22: the goldens and the tests that need a model runtime, and the only 4-thread golden run), golden-legacy (v0.18: golden and reference tests on the previous pins), docs (v0.19: mkdocs build --strict), package
│   ├── workflows/release.yml   # tag v*: version and dated CHANGELOG check, cibuildwheel x86_64/aarch64/macOS arm64/Windows AMD64, sdist, golden tests on the Linux wheel and (`golden-platform`) on the macOS and Windows wheels, PyPI, GitHub Release, `docs` (v0.19: GitHub Pages from the newest version tag); manual run: TestPyPI
│   ├── workflows/upstream.yml  # weekly: the newest reference libraries against the golden tests; v0.24: numpy-pre, the pinned references on the newest NumPy (pre-releases included) without numba and ensemble-boxes
│   ├── workflows/notebooks.yml # v0.19: executes docs/examples/*.ipynb on CPU (weekly and on changes)
│   ├── dependabot.yml          # GitHub Actions, and the four build-tool pins of requirements-build.txt
│   └── ISSUE_TEMPLATE/, pull_request_template.md
├── include/fastpipo/           # public C++ headers
│   ├── types.hpp               # Metric, Method, Semantics, PairSearch, MergeOptions, MergeResult
│   ├── merge.hpp               # merge<Geometry, T>() declaration
│   ├── geometry/hbb.hpp        # HbbGeometry: metric, metric_sv, metric64
│   ├── geometry/obb.hpp        # ObbGeometry: supervision's polygon overlap, corner envelopes for the grid
│   ├── geometry/eb_polygon.hpp # ensemble-boxes polygon clipping, shoelace area, rotated and quadrangle IoU (a different arithmetic from obb.hpp)
│   ├── algorithms/             # greedy_nmm.hpp (also NMS phase 1), nmm.hpp, soft_nms.hpp, fusion.hpp (WBF, NMW, neighbors), oriented_fusion.hpp (stepwise rotated/quadrangle WBF state, deferred corners since v0.20), fusion_nd.hpp (3D and 1D WBF), tv_nms.hpp (v0.13: torchvision's NMS kernel), oks_nms.hpp (v0.14: OKS, OKS NMS and soft OKS NMS, mmpose rules), rtmlib_nms.hpp (v0.15: rtmlib's `+ 1` NMS), tile_fragments.hpp (v0.16: the fragment and lone-fragment tests of the Ultralytics tile merge), pairwise.hpp (v0.21: box_iou_matrix), row_tools.hpp (v0.25: small row steps of a fusion call), tile_maps.hpp (v0.24: the two merges of merge_tile_maps); tv_nms.hpp also has tv_nms_many (v0.21: the images of a batch at once), near_pairs.hpp (v0.24: candidate pairs of the rotated NMS)
│   ├── decode/pose.hpp         # v0.15: row_argmax (SimCC axes, flattened heatmaps), gaussian_reflect (scipy's reflect-mode Gaussian blur, bit-exact; v0.24: gaussian_reflect_at, chosen pixels only); v0.20: row_argmax_finite (AVX2, fused NaN/inf check)
│   ├── decode/heatmaps.hpp     # v0.14: heatmap_argmax (torch's bicubic upsampling fused with the argmax, std::fma at the fused steps)
│   ├── decode/scores.hpp       # v0.13: scan_channel_major (YOLO score scan), scan_topk (activation + threshold + top-k) and all_finite (NaN/inf check of raw inputs)
│   ├── masks/                  # v0.8: crops.hpp (CropSet, dense <-> crops, shift_clip), bilinear.hpp (torch-formula kernel), decode.hpp (argmax / threshold / paste pipelines), overlap.hpp (supervision mask overlap, transitive merge)
│   ├── detail/cpu.hpp          # v0.11: FASTPIPO_X86_DISPATCH, FASTPIPO_TARGET, decode_cpuid (pure) and cpu_features() for GCC, clang and MSVC
│   ├── detail/parallel.hpp     # v0.21: the thread pool's API (parallel_for, parallel_chunks, planned_threads, set/get/reset_num_threads, set_default_provider, available_physical_cores)
│   ├── preprocess/pack.hpp     # v0.7 fused pass: channel order, (x / divisor - mean) / std, quantize, pad, NCHW/NHWC; float_to_half
│   └── spatial/                # grid.hpp (multi-level uniform grid; v0.21: for_each_candidate_shared, a thread-safe query), envelope_index.hpp (dynamic grid for moving fused boxes)
├── src/
│   ├── core/merge.cpp          # shared driver: buckets, rank, candidates, phase 2, output order
│   ├── core/soft_nms.cpp       # pair lists, decay sum, soft-NMS selection loop, ensemble-boxes NMS
│   ├── core/fusion.cpp         # ensemble-boxes WBF/NMW clustering, experimental WBF neighbors
│   ├── core/sv_fusion.cpp      # v0.25: supervision WBF on boxes, oriented boxes and masks (sources, weights, seeds)
│   ├── core/mask_rows.hpp      # v0.25 internal: row scans shared by masks.cpp and sv_fusion.cpp
│   ├── core/oriented_fusion.cpp # EbOrientedFusion: reference prefilter, candidate search, member sums, float32 rows
│   ├── core/fusion_nd.cpp      # eb_fuse_1d, eb_fuse_3d: clustering and fused rows of ensemble-boxes 3D and 1D WBF
│   ├── core/masks.cpp          # v0.8: everything under include/fastpipo/masks/ (compiled with -O3)
│   ├── core/scores.cpp         # v0.13: the two score scans and all_finite (compiled with -O3)
│   ├── core/oks_nms.cpp        # v0.14: oks, oks_nms, soft_oks_nms for float and double (own file: the module's -Os copy would be slow)
│   ├── core/pairwise_sum.hpp   # v0.25 internal: NumPy's pairwise sum
│   ├── core/pose.cpp           # v0.15: row_argmax, gaussian_reflect; v0.25: flip_average
│   ├── core/near_pairs.cpp     # v0.24: near_pairs; v0.25: points binned along x
│   ├── core/row_tools.cpp      # v0.25: the row steps of a fusion call, largest_first
│   ├── core/tile_fragments.cpp # v0.16: tile_fragments, lone_fragments (float32, exact)
│   ├── core/rtmlib_nms.cpp     # v0.15: rtmlib_nms<float|double> (own file: the module's -Os copy would be slow)
│   ├── core/heatmaps.cpp       # v0.14: heatmap_argmax
│   ├── core/tv_nms.cpp         # v0.13: tv_nms and tv_nms_by_class (v0.24), float and double (compiled with -O3: the module's -Os copy is scalar)
│   ├── core/parallel.cpp       # v0.21: the pool (workers, busy lock, nesting flag, fork check), physical-core detection (affinity, cgroup quota, macOS, Windows)
│   ├── core/parallel_buckets.hpp # v0.21 internal: for_each_bucket (independent buckets on the pool, the largest alone)
│   ├── core/parallel_sort.hpp  # v0.21 internal: parallel_sort_total (chunk sort + merge-path merges, equal to std::sort for a total order)
│   ├── core/score_order.hpp    # v0.24 internal: rows by descending score with a radix sort, ties by the rule of the caller
│   ├── core/pairwise.cpp       # v0.21: box_iou_matrix<float|double>
│   ├── core/pack.cpp           # the twelve instantiations of preprocess::pack (compiled with -O3; nanobind compiles module.cpp with -Os)
│   ├── core/bilinear_avx2.hpp  # v0.11: intrinsic AVX2 + FMA row kernels of the bilinear resize (across, down, threshold, argmax) on every compiler since v0.24; tested against the baseline loops
│   ├── core/overlap_avx2.hpp   # v0.24: overlap of a box with four boxes (box_iou_matrix, supervision soft-NMS pairs)
│   ├── core/tile_maps.cpp      # v0.24: center and blend merges of tile maps
│   ├── core/buckets.hpp        # internal: class buckets shared by the merge, soft-NMS and fusion drivers
│   ├── core/checks.hpp         # internal: O(n) precondition checks of the entry points (finite scores, ranges, indices, permutations)
│   └── bindings/module.cpp     # nanobind module only (_core.run_f32 / run_f64, run_obb_*, sv_pairs_* / eb_pairs_* / soft_select_* / eb_nms_*, sv_wbf, eb_fuse, seed_neighbors, sv_obb_pairs_*, _eb_iou, EbOrientedFusion, pack_<u8|u16|f32>_<f32|f16|u8|i8>)
├── python/fastpipo/            # Python package (import fastpipo as fpp)
│   ├── __init__.py             # public names; v0.22: the adapters sahi, supervision, ensemble_boxes load on first access (PEP 562)
│   ├── _api.py                 # validation, dtype policy, nms / greedy_nmm / nmm, dispatch to _core
│   ├── _obb.py                 # OBB corner merge, envelope and score of groups in NumPy (bit-exact with supervision)
│   ├── _result.py              # MergeResult, SoftNmsResult, FusionResult, DetectionResult (v0.13), Groups (keeper first), with_keeper, permute_rows
│   ├── _checks.py              # validators: check_real / check_threshold / check_int / check_option / check_bool (TypeError vs ValueError)
│   ├── _types.py               # aliases: Real (Python and NumPy real numbers) and the option strings (Metric, Semantics, ...)
│   ├── _threads.py             # v0.21: set_num_threads, get_num_threads, _default (FASTPIPO_NUM_THREADS, otherwise 1)
│   ├── py.typed                # marks the package as typed; the wheel also ships _core.pyi (nanobind_add_stub)
│   ├── _tiles.py               # merge_tiles for every method (soft_nms and wbf too; accepts Tiles)
│   ├── _soft_nms.py            # fpp.soft_nms: pair weights and every exp in NumPy; both supervision rules (0.33 re-selection, 0.32 closed form)
│   ├── _sv_compat.py           # v0.18: the installed supervision's release, where its helpers and non-warning kernels live (used by supervision.py only)
│   ├── _fusion.py              # fpp.weighted_boxes_fusion, non_maximum_weighted, ensemble-boxes rescale and experimental WBF
│   ├── _fusion_nd.py           # 3D and 1D WBF: visit order, scalar rescale, warnings replay, native entry point
│   ├── _oriented_fusion.py     # rotated/quadrangle WBF engine: per-box loop, NumPy calls between the C++ steps, batched precompute
│   ├── _fusion_exact.py        # supervision's Fraction branch of WBF (pure Python)
│   ├── ensemble_boxes.py       # drop-in for ensemble-boxes 1.0.11 (6 HBB functions, rotated, quadrangle, 3D and 1D WBF)
│   ├── _preprocess.py          # Preprocessor: validation, batch padding, per-image constants, call into the pack kernel
│   ├── _resize.py              # Resize, Letterbox, ResizeShorter, ResizeCrop, NoResize, Geometry (lazy cv2.resize)
│   ├── _normalize.py           # Normalize (presets, custom, per-image), Quantize
│   ├── _meta.py                # ImageMeta, BatchMeta: boxes between model input and original image
│   ├── _tiling.py              # Tiles, tile_grid (sahi / supervision layouts), crop_tiles
│   ├── _classify.py            # fpp.classify (activation, top-k, multi-label)
│   ├── _masks.py               # CropMasks, mask input validation (_as_crops)
│   ├── _order.py               # v0.24: rows by descending score with the tie keys (NMS, soft-NMS and fusion order)
│   ├── _decode.py              # semantic_masks, resize_masks, masks_from_prototypes, paste_masks (v0.12: mode=, outside=, crop windows)
│   ├── _pairwise.py            # v0.12: box_iou (HBB, OBB) and mask_iou, supervision semantics
│   ├── _mask_merge.py          # nms / greedy_nmm / soft_nms decided on masks (supervision semantics)
│   ├── _decode_detect.py       # v0.13: decode_yolo (also OBB, probiou), decode_end2end, decode_detr, decode_detr_topk, _prepare_raw, _map_boxes
│   ├── _decode_torchvision.py  # v0.13: decode_faster_rcnn / retinanet / fcos / ssd, box coders, clipping, resize_boxes
│   ├── _top_down.py            # v0.15: TopDownMeta, top_down_crop (lazy cv2), decode_simcc(_3d), flip averaging, decode_vitpose (rtmlib and transformers rules)
│   ├── _keypoints.py           # v0.14: oks_nms, soft_oks_nms, keypoint validation (_prepare_keypoints), extent boxes and areas, keypoints= carrying (_carried)
│   ├── _anchors.py             # v0.13: grid_anchors, ssd_default_boxes (bit-exact with torchvision), _TV_ANCHORS presets
│   ├── _ultra_tiles.py         # v0.16: merge_tiles(semantics="ultralytics") (shift, extents, kernels, two NMS passes, keypoints, masks) and merge_tile_maps
│   ├── sahi.py                 # array entry points, Fast*Postprocess classes, register() / unregister()
│   └── supervision.py          # with_nms, with_nmm, with_soft_nms, with_fusion for sv.Detections (also oriented and masks); array soft-NMS (HBB and oriented) and WBF
├── tests/
│   ├── cmake/                  # v0.11: run_consumer.sh installs Release and Debug and builds consumer/ (a CMake project that builds against the installed package (find_package, exported FP flag)
│   ├── cpp/                    # Catch2 tests (test_cpu, test_hbb, test_obb, test_grid, test_merge, test_soft_nms, test_fusion, test_eb_polygon, test_oriented_fusion, test_fusion_nd, test_pack, test_masks, test_checks, test_tv_nms, test_scores, test_oks_nms, test_heatmaps, test_pose, test_rtmlib_nms, test_tile_fragments, test_near_pairs, test_pairwise, test_tile_maps, test_score_order, test_row_tools; v0.21: test_parallel, test_threads_fusion, test_threads_masks, test_threads_decode, and the thread-count cases in test_merge)
│   └── python/
│       ├── test_*_cases.py, test_*_validation.py, test_merge_tiles.py, test_obb_cases.py, test_obb_validation.py, test_soft_nms_cases.py, test_wbf_cases.py, test_ensemble_boxes_validation.py, test_tiling_cases.py, test_tiling_validation.py, test_edge_cases.py, test_v010_api.py (v0.10 conventions), test_typing.py (`__all__`, hints, `py.typed`, stub), test_pack_kernel.py, test_normalize_cases.py, test_resize_geometry.py, test_meta_cases.py, test_preprocess_cases.py, test_preprocess_validation.py, test_v08_hardening.py, test_v09_bindings.py, test_v09_validation.py, test_decode_yolo.py, test_decode_detr.py, test_decode_torchvision.py, test_anchors.py, test_oks_nms.py, test_keypoints_carry.py, test_merge_tiles_keypoints.py, test_decode_keypoint_rcnn.py, test_top_down_crop.py, test_decode_simcc.py, test_decode_vitpose.py, test_decode_rtmo.py, test_tiling_ultralytics.py, test_tile_fragments_kernel.py, test_merge_tiles_ultralytics.py, test_merge_tile_maps.py, test_ultralytics_shim.py, test_sv_compat.py (v0.18: supervision release and module lookup), test_bilinear_index.py (v0.18: torch 2.15 source index), test_gen_api.py, test_docs_hook.py, test_example_assets.py, test_notebooks_static.py (v0.19: API pages, site hook, notebook inputs and committed notebooks), test_agent_files.py (v0.20: AGENTS.md size, CLAUDE.md import, no .kiro paths), test_overhead_paths.py, test_decode_simcc_fused.py, test_top_down_dark.py, test_oriented_deferred.py, test_masks_dense_alloc.py (v0.20: the input rules and bit equality of the faster paths), test_score_order.py (v0.24: `_order.by_score` against `np.lexsort`), test_repo_versions.py (v0.20: version strings that move together), test_threads.py and test_thread_equality.py (v0.21: settings, environment, fork, exit, DataLoader; every public function at 1, 2, 7, 64 threads and the default), test_lazy_adapters.py (v0.22: `import fastpipo` leaves the adapters unimported; each stays reachable), test_ci_changes.py (v0.22: which changes skip which CI jobs), test_workflows.py (mmpose and rtmlib wheels where the goldens run; v0.22: golden-ml's list, serial wallclock guards, matrix jobs never skipped whole), test_require_references.py   # no reference library
│       ├── test_bench_harness.py, test_bench_runner.py, test_bench_data.py, test_bench_page.py   # v0.17: the benchmark harness (timing, registry and runner, catalogue and fetch, page)
│       ├── reference/          # v0.17: the probes of reference behavior (probes_v0_4/5/6.py) and test_probes.py (the 14 probes CI ran as scripts before)
│       ├── bilinear_reference.py   # test-only NumPy reference of the bilinear kernel (correctly rounded float32 FMA)
│       ├── conftest.py         # hypothesis profiles; FASTPIPO_REQUIRE_REFERENCES hook (a skipped reference import fails)
│       ├── golden/             # versions.py, test_versions_helper.py and sv_refs.py (v0.18: which rule the installed reference has, and supervision's array functions without a deprecated name); test_random_sahi.py and test_random_supervision.py (v0.25: random ids, names, `data`, masks and shifts; every field of the result), supervision_036.py and test_supervision_removals.py (v0.25: the adapter without what supervision 0.36 removes); vs SAHI (numpy and numba), SAHI + PR #1524 rule, supervision and a real InferenceSlicer,
│       │                       # ensemble-boxes (ensemble_reference.py holds the comparison helpers), torchvision, Ultralytics, torch, transformers;
│       │                       # sahi_methods.py holds the shared matrix, sahi_reference.py re-exports benchmarks/harness/references.py; decode_compare.py (v0.13) is the comparison helper of the decoder goldens;
│       │                       # mmpose_reference.py (v0.14) loads mmpose 1.3.2 `nms.py` from the wheel of FASTPIPO_MMPOSE_WHEEL, oks_cases.py generates the OKS cases;
│       │                       # rtmlib_reference.py (v0.15) is a thin wrapper of benchmarks/harness/rtmlib_reference.py that turns an unavailable wheel into a skip,
│       │                       # the payload generator and the shim of v0.16 are in benchmarks/harness/ (ultralytics_payloads.py, ultralytics_shim.py),
│       └── property/           # grid vs brute force; hypothesis invariants
├── benchmarks/                 # v0.17: the benchmark suite (see benchmarks/README.md)
│   ├── run.py                  # the command line: list, fetch, run, page, data
│   ├── colab.py, colab_vm.py   # the suite on a Google Colab VM: the driver here, and its part that runs on the VM
│   ├── DATA.md                 # generated from harness/catalogue.py: every dataset, model, checkpoint and clone with source, license, citation, sha256
│   ├── README.md               # how to run, fetch, read and add a benchmark; the claim inventory
│   ├── requirements-quick.txt  # the CPU references of the quick suite (no torch)
│   ├── harness/                # timing.py (the interleaved protocol), report.py, registry.py (@benchmark, Case), runner.py, catalogue.py, fetch.py,
│   │                           # derived.py (inputs built on demand), builders.py, dota.py, nd_models.py, sliced.py, page.py, data_md.py, compare.py,
│   │                           # references.py (SAHI and supervision reference runs, ambiguity), models.py, synthetic.py (the synthetic box sets),
│   │                           # inputs.py (where the cached inputs live and whether they are there),
│   │                           # rtmlib_reference.py, ultralytics_shim.py (test shim of Ultralytics' payload format and register()), ultralytics_payloads.py
│   ├── suites/                 # one file per feature: merge, tiling, obb, fusion, fusion_oriented, fusion_nd, preprocess, masks, keypoints, top_down, ultralytics, overhead (v0.20: the fixed cost per call)
│   └── results/                # run directories (git-ignored except v0.25/, the committed full run on a Google Colab T4 High-RAM runtime) and the generated README.md page (the old results are at git 4feadc5)
├── tools/                      # check_dist.py (wheel and sdist contents), bench_simd.py (AVX2 against baseline loops, Windows CI),
│                               # gen_api.py (v0.19: docs/api/ from the docstrings, --check), mkdocs_hooks.py (root files on the site, link rewriting),
│                               # run_notebooks.py (executes the notebooks with nbclient), ci_changes.py (v0.22: which CI jobs a change needs)
└── docs/
    ├── api/                    # v0.19: generated API reference (tools/gen_api.py), committed
    ├── guide/                  # v0.19: one guide per task (moved from the README) and index.md (with the roadmap)
    ├── examples/               # v0.19: nine notebooks committed with outputs, _assets.py (pinned inputs), requirements.txt
    ├── benchmarks.md           # v0.19: the page of the committed full run (benchmarks/run.py page)
    ├── architecture.md         # layers, algorithm structure, grid, where each semantics rule lives
    ├── semantics.md            # exact SAHI / supervision / ensemble-boxes rules and golden test criteria
    └── decisions.md            # decision log
```
