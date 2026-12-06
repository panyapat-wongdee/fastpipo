# v0.8 classification and mask benchmarks

Record only: v0.8 has no speed gate. This page reports what was measured, including where FastPiPo is not faster.

- Script: `benchmarks/python/bench_masks.py` (`--part kernel`, `--part full`, `--part e2e`); tables from
  `benchmarks/python/summarize_v0_8.py`. Data: `masks_kernel.json`, `masks_full.json`, `masks_e2e.json` and
  `masks_e2e_compact.json` (the slicer with `compact_masks=True`).
- Measured on 6 Dec 2026 at commit `aaf69d7` (the JSON files say "dirty" because the results directory was untracked while
  they were written). Machine: Intel Xeon Gold 5218 @ 2.30 GHz (AVX2 and AVX-512; 64 logical CPUs, shared host, load average
  about 2.8), Linux 5.4, Python 3.12.16, NumPy 2.5.4, torch 2.11.0, torchvision 0.26.0, ultralytics 8.4.222, supervision 0.32.3,
  SAHI 0.14.1, numba 0.68.1. GPU for the end-to-end run: Quadro RTX 8000.
- Threads: FastPiPo is single-threaded. torch runs with 1 thread in the decoder comparison (`--threads 1`); supervision's
  mask overlap is a NumPy matmul (BLAS, the host default). Median (p95) in ms, variants interleaved, 8 repeats for the kernel
  level (one warm-up), 5 for the supervision adapter and the end-to-end level, 3 for SAHI.
- Masks: random ellipses and rectangles of about 6% of the shorter image side, clustered so that many overlap; distinct
  scores, three classes. Pre-built crops are used at the kernel level; the full call includes the dense to crops conversion
  and, for greedy NMM, building the dense output.
- Not measured: supervision's dense path at 500 masks (1080p) and at 4K, where one call takes minutes. FastPiPo at 1,000
  masks is not in the tables either (the 500-mask rows show the trend). The decoders were compared on CPU only.

## Level 1, kernel

| level | case | what | FastPiPo | reference | speedup |
| --- | --- | --- | ---: | ---: | ---: |
| kernel | mask_merge 1080x1920 n=100 | NMS vs nms_supervision_dense | 1.83 (1.89) | 1126.62 (1158.58) | 615.13x |
| kernel | mask_merge 1080x1920 n=100 | NMS vs nms_supervision_compact | 1.83 (1.89) | 13.98 (14.79) | 7.64x |
| kernel | mask_merge 1080x1920 n=100 | NMM grouping vs nmm_groups_supervision_dense | 3.12 (3.27) | 7440.99 (7573.98) | 2385.75x |
| kernel | mask_merge 1080x1920 n=100 | NMM grouping vs nmm_groups_supervision_compact | 3.12 (3.27) | 26.83 (28.18) | 8.60x |
| kernel | mask_merge 1080x1920 n=500 | NMS vs nms_supervision_compact | 8.42 (14.63) | 199.85 (213.07) | 23.72x |
| kernel | mask_merge 1080x1920 n=500 | NMM grouping vs nmm_groups_supervision_compact | 22.15 (28.37) | 274.08 (281.02) | 12.38x |
| kernel | mask_merge 2160x3840 n=100 | NMS vs nms_supervision_compact | 3.68 (3.95) | 21.87 (22.06) | 5.94x |
| kernel | mask_merge 2160x3840 n=100 | NMM grouping vs nmm_groups_supervision_compact | 11.96 (12.40) | 31.01 (32.23) | 2.59x |
| kernel | masks_from_prototypes 20 masks, 160x160 protos, 1080x1920 | YOLO-seg masks vs ultralytics_process_mask_native | 208.85 (257.50) | 291.35 (292.65) | 1.40x |
| kernel | masks_from_prototypes 20 masks, 160x160 protos, 1080x1920 | YOLO-seg masks, crop output vs ultralytics_process_mask_native | 191.47 (233.40) | 291.35 (292.65) | 1.52x |
| kernel | paste_masks 100 masks 28x28, 1080x1920 | paste_masks vs torchvision_paste_masks_in_image_gt | 211.93 (227.64) | 1268.08 (1277.37) | 5.98x |
| kernel | paste_masks 100 masks 28x28, 1080x1920 | paste_masks, crop output vs torchvision_paste_masks_in_image_gt | 305.03 (310.54) | 1268.08 (1277.37) | 4.16x |
| kernel | semantic_masks 19 classes 270x480 -> 1080x1920 | semantic_masks vs torch_interpolate_argmax | 102.73 (109.54) | 575.88 (592.74) | 5.61x |

- Mask NMS and the NMM grouping decide on crops of the masks, so the cost follows the area of the masks, not the image. The
  large ratios against supervision's dense path (615× and 2,386×) compare crops with a full-image matmul; the fair rows
  are the `CompactMask` ones (2.6× to 23.7×, smaller at 4K because the masks cover more pixels).
- `masks_from_prototypes` is 1.4× to 1.5× faster than Ultralytics `process_mask_native`: the upsample and threshold of the
  whole region dominate for 20 large boxes, so there is little to save. `output="crop"` is not faster than dense here (it
  computes the same pixels and then cuts crops).
- `paste_masks` and `semantic_masks` are 6.0× and 5.6× faster than torchvision and `torch.nn.functional.interpolate` +
  `argmax` on one CPU thread. The bilinear loop has an AVX2 + FMA build chosen at run time (2.2× over the baseline loop, same bits).

## Level 2, full call

| level | case | what | FastPiPo | reference | speedup |
| --- | --- | --- | ---: | ---: | ---: |
| full | supervision_adapter 1080x1920 n=100 dense | with_nms vs with_nms_supervision | 190.57 (204.35) | 1331.97 (2125.29) | 6.99x |
| full | supervision_adapter 1080x1920 n=100 dense | with_nmm vs with_nmm_supervision | 297.37 (302.60) | 7735.13 (7914.65) | 26.01x |
| full | supervision_adapter 1080x1920 n=100 dense | with_soft_nms vs with_soft_nms_supervision | 198.18 (212.17) | 1306.09 (2058.71) | 6.59x |
| full | supervision_adapter 1080x1920 n=100 compact | with_nms vs with_nms_supervision | 4.81 (4.93) | 17.40 (17.48) | 3.62x |
| full | supervision_adapter 1080x1920 n=100 compact | with_nmm vs with_nmm_supervision | 10.88 (12.80) | 37.51 (39.52) | 3.45x |
| full | supervision_adapter 1080x1920 n=100 compact | with_soft_nms vs with_soft_nms_supervision | 4.80 (7.25) | 16.61 (17.57) | 3.46x |
| full | supervision_adapter 1080x1920 n=300 compact | with_nms vs with_nms_supervision | 12.23 (14.53) | 82.13 (82.24) | 6.72x |
| full | supervision_adapter 1080x1920 n=300 compact | with_nmm vs with_nmm_supervision | 27.13 (27.71) | 166.29 (169.22) | 6.13x |
| full | supervision_adapter 1080x1920 n=300 compact | with_soft_nms vs with_soft_nms_supervision | 11.42 (11.73) | 82.90 (85.85) | 7.26x |
| full | sahi_dropin_masks 640x640 39 predictions | Greedy NMM drop-in vs sahi_GreedyNMMPostprocess | 10.10 (10.28) | 10.72 (10.83) | 1.06x |
| full | sahi_dropin_masks 640x640 119 predictions | Greedy NMM drop-in vs sahi_GreedyNMMPostprocess | 30.33 (31.33) | 31.32 (31.86) | 1.03x |

- With dense `bool` masks the adapter pays for the conversion to crops (about 25 ms for 100 masks at 1080p) and, for
  `with_nmm`, for building the dense merged masks; it is still 6.6× to 26× faster than supervision's own dense path.
- With `CompactMask` the gain is 3.5× to 7.3×.
- The SAHI drop-in with masks is **1.03× to 1.06×**: SAHI's polygon merge (`merge_object_prediction_pair`, shapely) is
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

## What these numbers do not show

- No dense-scene model with masks (the plan prefers VisDrone-style models), no 1,000-mask rows for FastPiPo's own
  sweep, no GPU decoders (GPU kernels are not in scope), no ARM numbers.
- Results are from one shared machine and are not final.
