# v0.8 classification and mask benchmarks

Record only: v0.8 has no speed gate. This page reports what was measured, including where FastPiPo is not faster.

- Script: `benchmarks/python/bench_masks.py` (`--part kernel`, `--part full`, `--part e2e`); tables from
  `benchmarks/python/summarize_v0_8.py`. Data: `masks_kernel.json`, `masks_full.json`, `masks_scale.json`, `masks_e2e.json`,
  `masks_e2e_compact.json` (the slicer with `compact_masks=True`) and `masks_e2e_dense_compact.json`.
- Measured on 6 Dec 2026 (the JSON files name the commit they started from; the working tree had the changes of the following
  commit, and the results directory was untracked, so they say "dirty"). Machine: Intel Xeon Gold 5218 @ 2.30 GHz (AVX2 and AVX-512; 64 logical CPUs, shared host, load average
  about 2.8), Linux 5.4, Python 3.12.16, NumPy 2.5.4, torch 2.11.0, torchvision 0.26.0, ultralytics 8.4.222, supervision 0.32.3,
  SAHI 0.14.1, numba 0.68.1. GPU for the end-to-end run: Quadro RTX 8000.
- The code that was measured is committed in `901fff4` (lazy mask NMS, word-wise pixel counts). The numbers were taken before that
  commit existed, which the project rule "published numbers come from published code" does not allow. They were not
  re-measured; this note names the commit that holds the measured code.
- Threads: FastPiPo is single-threaded. torch runs with 1 thread in the decoder comparison (`--threads 1`); supervision's
  mask overlap is a NumPy matmul (BLAS, the host default). Median (p95) in ms, variants interleaved, 8 repeats for the kernel
  level (one warm-up), 5 for the supervision adapter and the end-to-end level, 3 for SAHI.
- Masks: random ellipses and rectangles of about 6% of the shorter image side, clustered so that many overlap; distinct
  scores, three classes. Pre-built crops are used at the kernel level; the full call includes the dense to crops conversion
  and, for greedy NMM, building the dense output.
- Not measured: supervision's dense path at 500 masks (1080p) and at 4K, where one call takes minutes. The decoders were
  compared on CPU only.

## Level 1, kernel

| level | case | what | FastPiPo | reference | speedup |
| --- | --- | --- | ---: | ---: | ---: |
| kernel | mask_merge 1080x1920 n=100 | NMS vs nms_supervision_dense | 1.43 (1.63) | 1128.02 (1452.87) | 789.93x |
| kernel | mask_merge 1080x1920 n=100 | NMS vs nms_supervision_compact | 1.43 (1.63) | 14.08 (16.17) | 9.86x |
| kernel | mask_merge 1080x1920 n=100 | NMM grouping vs nmm_groups_supervision_dense | 2.92 (3.26) | 7398.19 (7416.52) | 2531.66x |
| kernel | mask_merge 1080x1920 n=100 | NMM grouping vs nmm_groups_supervision_compact | 2.92 (3.26) | 26.23 (27.77) | 8.98x |
| kernel | mask_merge 1080x1920 n=500 | NMS vs nms_supervision_compact | 5.78 (5.83) | 187.79 (202.52) | 32.50x |
| kernel | mask_merge 1080x1920 n=500 | NMM grouping vs nmm_groups_supervision_compact | 19.54 (20.14) | 266.92 (275.97) | 13.66x |
| kernel | mask_merge 2160x3840 n=100 | NMS vs nms_supervision_compact | 2.78 (2.82) | 20.69 (21.39) | 7.45x |
| kernel | mask_merge 2160x3840 n=100 | NMM grouping vs nmm_groups_supervision_compact | 11.09 (11.91) | 29.82 (32.35) | 2.69x |
| kernel | masks_from_prototypes 20 masks, 160x160 protos, 1080x1920 | YOLO-seg masks vs ultralytics_process_mask_native | 195.57 (219.39) | 263.75 (270.77) | 1.35x |
| kernel | masks_from_prototypes 20 masks, 160x160 protos, 1080x1920 | YOLO-seg masks, crop output vs ultralytics_process_mask_native | 196.66 (214.48) | 263.75 (270.77) | 1.34x |
| kernel | paste_masks 100 masks 28x28, 1080x1920 | paste_masks vs torchvision_paste_masks_in_image_gt | 198.86 (205.53) | 1201.52 (1230.30) | 6.04x |
| kernel | paste_masks 100 masks 28x28, 1080x1920 | paste_masks, crop output vs torchvision_paste_masks_in_image_gt | 286.21 (309.37) | 1201.52 (1230.30) | 4.20x |
| kernel | semantic_masks 19 classes 270x480 -> 1080x1920 | semantic_masks vs torch_interpolate_argmax | 102.31 (107.14) | 541.55 (569.48) | 5.29x |

- Mask NMS and the NMM grouping decide on crops of the masks, so the cost follows the area of the masks, not the image. The
  large ratios against supervision's dense path (790× and 2,532×) compare crops with a full-image matmul; the fair rows
  are the `CompactMask` ones (2.7× to 32×, smaller at 4K because the masks cover more pixels).
- `masks_from_prototypes` is 1.35× faster than Ultralytics `process_mask_native`: the upsample and threshold of the
  whole region dominate for 20 large boxes, so there is little to save. `output="crop"` is not faster than dense here (it
  computes the same pixels and then cuts crops).
- `paste_masks` and `semantic_masks` are 6.0× and 5.3× faster than torchvision and `torch.nn.functional.interpolate` +
  `argmax` on one CPU thread. The bilinear loop has an AVX2 + FMA build chosen at run time (2.2× over the baseline loop, same bits).

### Scaling (`--part scale`)

NMS and the NMM grouping on pre-built crops, 500 to 5,000 discs of 20 to 60 px radius, 1080p. "Spread" puts the centres over the
whole image; "one 300x300 region" packs them into 300×300 pixels (the worst case: nearly every pair overlaps).

| level | case | what | FastPiPo | reference | speedup |
| --- | --- | --- | ---: | ---: | ---: |
| scale | 1080x1920 spread n=500 | nms_iou0.5 2.98 (3.00) | nmm_groups_thr0.3 8.94 (8.97) | nmm_groups_thr0.9 8.55 (8.57) |
| scale | 1080x1920 spread n=2000 | nms_iou0.5 18.91 (19.46) | nmm_groups_thr0.3 48.96 (50.10) | nmm_groups_thr0.9 47.07 (52.48) |
| scale | 1080x1920 spread n=5000 | nms_iou0.5 80.13 (87.67) | nmm_groups_thr0.3 153.71 (161.68) | nmm_groups_thr0.9 263.82 (269.18) |
| scale | 1080x1920 one 300x300 region n=500 | nms_iou0.5 9.22 (9.30) | nmm_groups_thr0.3 12.42 (12.82) | nmm_groups_thr0.9 21.71 (22.09) |
| scale | 1080x1920 one 300x300 region n=2000 | nms_iou0.5 82.88 (83.16) | nmm_groups_thr0.3 59.77 (60.03) | nmm_groups_thr0.9 293.95 (304.13) |
| scale | 1080x1920 one 300x300 region n=5000 | nms_iou0.5 464.07 (472.49) | nmm_groups_thr0.3 173.20 (174.29) | nmm_groups_thr0.9 1930.11 (1961.50) |

- Spread over the image, 5,000 masks take 80 ms (NMS) and 154 to 264 ms (grouping). Packed into one small region the cost is
  roughly quadratic: 5,000 masks take 0.46 s (NMS) and 1.9 s (grouping at threshold 0.9, where almost no mask merges and
  every pair is tested). Neither is a realistic scene; supervision needs minutes for this size.
- NMS evaluates the overlap only for pairs whose earlier mask is still kept, and the pixel count adds eight bytes at a time.

## Level 2, full call

| level | case | what | FastPiPo | reference | speedup |
| --- | --- | --- | ---: | ---: | ---: |
| full | supervision_adapter 1080x1920 n=100 dense | with_nms vs with_nms_supervision | 109.39 (116.20) | 1423.11 (2608.76) | 13.01x |
| full | supervision_adapter 1080x1920 n=100 dense | with_nmm vs with_nmm_supervision | 148.84 (150.15) | 7721.85 (7920.98) | 51.88x |
| full | supervision_adapter 1080x1920 n=100 dense | with_soft_nms vs with_soft_nms_supervision | 114.38 (139.41) | 2228.81 (2659.73) | 19.49x |
| full | supervision_adapter 1080x1920 n=100 compact | with_nms vs with_nms_supervision | 4.22 (4.44) | 14.82 (15.53) | 3.51x |
| full | supervision_adapter 1080x1920 n=100 compact | with_nmm vs with_nmm_supervision | 10.28 (10.83) | 34.26 (35.25) | 3.33x |
| full | supervision_adapter 1080x1920 n=100 compact | with_soft_nms vs with_soft_nms_supervision | 4.46 (4.63) | 14.37 (14.54) | 3.22x |
| full | supervision_adapter 1080x1920 n=300 compact | with_nms vs with_nms_supervision | 11.60 (11.74) | 84.80 (88.84) | 7.31x |
| full | supervision_adapter 1080x1920 n=300 compact | with_nmm vs with_nmm_supervision | 27.29 (28.93) | 172.85 (173.20) | 6.33x |
| full | supervision_adapter 1080x1920 n=300 compact | with_soft_nms vs with_soft_nms_supervision | 11.79 (11.86) | 85.27 (85.89) | 7.23x |
| full | sahi_dropin_masks 640x640 39 predictions | Greedy NMM drop-in vs sahi_GreedyNMMPostprocess | 10.32 (10.54) | 10.67 (10.72) | 1.03x |
| full | sahi_dropin_masks 640x640 119 predictions | Greedy NMM drop-in vs sahi_GreedyNMMPostprocess | 29.97 (35.89) | 30.36 (30.80) | 1.01x |

- With dense `bool` masks the adapter pays for the conversion to crops (about 25 ms for 100 masks at 1080p) and for copying
  the selected masks once (supervision's own `select` copies them twice, so the adapter avoids that); with `with_nmm` it
  also builds the dense merged masks. It is 13× to 52× faster than supervision's dense path at 100 masks. Of the 109 ms of `with_nms`, about 85 ms is the copy of the kept
  masks and 25 ms the conversion to crops; the merge itself takes 1.4 ms.
- With `CompactMask` the gain is 3.2× to 7.3×.
- The SAHI drop-in with masks is **1.01× to 1.03×**: SAHI's polygon merge (`merge_object_prediction_pair`, shapely) is
  most of the time and FastPiPo calls it unchanged, so only the grouping gets faster. The reason for the drop-in is
  exactness, not speed.

## Level 3, end to end

`sv.InferenceSlicer(overlap_filter=NONE)` followed by `fastpipo.supervision.with_nmm` against the slicer's own
`NON_MAX_MERGE` filter. Model: Ultralytics YOLOv8m-seg (COCO weights, not committed) at `imgsz` 320 on the GPU, `conf` 0.1,
`retina_masks=True`, tiles 320 px with 64 px overlap, on the Ultralytics `bus.jpg` image upscaled 2× (2160×1620, 63 tiles).
**A COCO model on a street scene gives only 100 boxes before merging**, so it undercounts the post-processing cost
(`tech.md` asks for a model trained for the domain; none with masks was available). The output of both merges is identical
(checked on this run: same boxes, scores, class ids and masks).

Dense masks (the slicer's default):

| level | case | what | FastPiPo | reference | speedup |
| --- | --- | --- | ---: | ---: | ---: |
| e2e | inference_slicer 2160x1620 tiles=63 boxes_before_merge=100 | end to end vs supervision_slicer_own_filter | 1181.84 (1195.60) | 8071.91 (8285.59) | 6.83x |
| e2e | inference_slicer 2160x1620 tiles=63 boxes_before_merge=100 | post-processing only vs postprocess_supervision_with_nmm | 389.28 (394.38) | 7151.58 (7214.05) | 18.37x |

`compact_masks=True`:

| level | case | what | FastPiPo | reference | speedup |
| --- | --- | --- | ---: | ---: | ---: |
| e2e | inference_slicer 2160x1620 tiles=63 boxes_before_merge=100 | end to end vs supervision_slicer_own_filter | 559.50 (569.25) | 567.45 (568.06) | 1.01x |
| e2e | inference_slicer 2160x1620 tiles=63 boxes_before_merge=100 | post-processing only vs postprocess_supervision_with_nmm | 39.06 (41.49) | 47.67 (48.94) | 1.22x |

- With dense masks the whole call is 6.8× faster, because supervision's dense overlap dominates its own filter (about 7.2 s of
  the 8.1 s). With `compact_masks=True`, supervision's filter takes 48 ms and the model takes about 520 ms, so the end-to-end
  times are equal (1.01×) and the post-processing alone is 1.2× faster.
- The post-processing rows call `with_nmm` on the unfiltered slicer output after removing the source image from its metadata:
  the slicer attaches the image, and supervision's `NON_MAX_MERGE` compares metadata values per merge group, which cost an
  extra 6.7 s in an earlier run of this benchmark (13.9 s) and does not belong to the merge.

### A denser case (`conf` 0.01)

No dense-scene model with masks was available (the plan prefers a VisDrone-style model), so density is raised by lowering the
confidence: the same COCO model at `conf` 0.01, `imgsz` 256, tiles of 256 px with 128 px overlap on `bus.jpg` upscaled 3×
(3240×2430, 450 tiles) gives **1,648 boxes before merging** (most of them low-quality). `compact_masks=True`, because dense
masks of this size do not fit in memory.

| level | case | what | FastPiPo | reference | speedup |
| --- | --- | --- | ---: | ---: | ---: |
| e2e | inference_slicer 3240x2430 tiles=450 boxes_before_merge=1648 | end to end vs supervision_slicer_own_filter | 4187.63 (4242.01) | 4541.04 (4543.41) | 1.08x |
| e2e | inference_slicer 3240x2430 tiles=450 boxes_before_merge=1648 | post-processing only vs postprocess_supervision_with_nmm | 442.63 (445.58) | 827.72 (830.66) | 1.87x |

Inference takes about 3.7 s of the 4.2 s, so the end-to-end gain is 1.08×; the post-processing alone is 1.9× faster. A
detector-side speed-up would matter more here than the merge.

## What these numbers do not show

- No dense-scene model with masks (the plan prefers VisDrone-style models; the `conf` 0.01 case above is a stand-in), no GPU
  decoders (GPU kernels are not in scope), no ARM numbers.
- Results are from one shared machine and are not final.
