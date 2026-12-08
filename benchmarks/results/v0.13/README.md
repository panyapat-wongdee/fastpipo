# v0.13 decoding benchmarks

Record only: v0.13 has no speed gate (equality with the reference post-processing is the gate, see `tests/python/golden/`).
Speed is a by-product. Single-machine numbers on synthetic tensors, not final.

- Script: `benchmarks/python/bench_decode.py` (`--part kernel`, `--part full`); tables from
  `benchmarks/python/summarize_v0_13.py`. Data: `decode.json`.
- Code measured: commit `9763442` (`git_dirty: false` in the JSON). Measured on 8 Dec 2026.
- Machine: Intel Xeon Gold 5218 @ 2.30 GHz (AVX2 and AVX-512; 64 logical CPUs, shared host, load average 3 to 5), Linux 5.4,
  Python 3.12.16, NumPy 2.5.5, torch 2.11.0 (CPU), torchvision 0.26.0, transformers 5.26.0, Ultralytics 8.4.222. FastPiPo is
  single-threaded; torch runs with 1 thread (`--threads 1`, `OMP_NUM_THREADS=1`).
- Protocol: median (p95) in ms, 10 repeats after 2 warm-ups, variants interleaved. The host is shared, so p95 can sit above the
  median. The reference gets torch tensors built outside the timed region; FastPiPo gets the NumPy arrays and includes its own
  input checks (a finite scan of every raw array, 0.45 ms for 84 x 33,600 floats) in the time.
- Data: generated raw tensors with clustered boxes. The scores are mostly far below the thresholds (about 2% of the RetinaNet scores,
  1% of the YOLO anchors, 8% in the dense YOLO case are above them) and are not what a trained model gives. The numbers show how the
  decoders scale with the raw size and the candidate count, not what a real model gives.
- **Level 3 (a real model per family, end to end) was not measured in this round:** it needs weights (a VisDrone fine-tune for
  YOLO, torchvision COCO weights, an RT-DETR checkpoint) that are not in the repository and are not on this machine. The script does
  not contain untested end-to-end code; run a real model through the decoders and the reference function on the developer's machine
  before quoting any end-to-end number.
- GPU-resident reference numbers (a decoder that runs on the GPU in the training library) were not measured: this machine has none
  free for the benchmark. When they are, FastPiPo's number must include the device-to-host copy of the raw tensor.

## Kernels

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| yolo_score_scan: fastpipo_scan_best_class vs torch_amax_transpose_max | (84, 8400) float32 | 0.31 (0.32) | 0.96 (1.00) | 3.10x |
| yolo_score_scan: fastpipo_scan_multi_label vs torch_amax_transpose_max | (84, 8400) float32 | 0.33 (0.33) | 0.96 (1.00) | 2.97x |
| yolo_score_scan: fastpipo_scan_best_class vs torch_amax_transpose_max | (84, 33600) float32 | 1.16 (1.19) | 2.92 (3.03) | 2.52x |
| yolo_score_scan: fastpipo_scan_multi_label vs torch_amax_transpose_max | (84, 33600) float32 | 1.19 (1.24) | 2.92 (3.03) | 2.46x |
| nms_rule: fastpipo_tv_nms vs torchvision_nms | 2000 boxes | 3.61 (3.74) | 8.83 (9.01) | 2.45x |
| nms_rule: fastpipo_tv_nms vs torchvision_nms | 10000 boxes | 66.80 (68.35) | 230.40 (232.95) | 3.45x |
| sigmoid_topk_level: fastpipo_scan_topk_sigmoid vs torch_sigmoid_threshold_topk | (30000, 91) | 3.24 (3.44) | 15.68 (16.09) | 4.84x |
| sigmoid_topk_level: fastpipo_scan_topk_sigmoid vs torch_sigmoid_threshold_topk | (120000, 91) | 11.62 (12.26) | 81.26 (82.23) | 6.99x |

- The YOLO scan reads the `(C, A)` block in place; the torch line is the reference's own first steps (`amax`, the transpose, the
  candidate gather and `max`). `tv_nms` is torchvision's rule reimplemented: with the vectorizable loop compiled for speed it is
  2.6x to 3.5x faster than `torchvision.ops.nms` on random boxes with few suppressions. `scan_topk` activates, thresholds and cuts a
  `(rows, classes)` matrix without building the activated array.

## Full decoder calls

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 8400) default, 89 candidates | 0.77 (0.81) | 1.35 (1.39) | 1.76x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 8400) multi_label, 89 candidates | 0.77 (0.82) | 1.35 (1.39) | 1.75x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 8400) default, 674 candidates | 1.37 (1.43) | 2.47 (2.51) | 1.80x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 8400) multi_label, 674 candidates | 1.39 (1.46) | 2.54 (2.57) | 1.83x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 33600) default, 340 candidates | 2.54 (2.61) | 3.27 (3.31) | 1.29x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 33600) multi_label, 340 candidates | 2.56 (2.67) | 3.31 (3.38) | 1.29x |
| decode_yolo_obb: fastpipo_decode_yolo_obb vs ultralytics_non_max_suppression_obb | (20, 3000) | 1.22 (1.32) | 3.18 (3.28) | 2.61x |
| decode_detr: fastpipo_decode_detr vs transformers_DetrImageProcessor | 300 queries, 92 logits | 0.54 (0.55) | 0.59 (0.64) | 1.10x |
| decode_detr_topk: fastpipo_decode_detr_topk vs transformers_RTDetrImageProcessor | 300 queries, 80 classes | 0.66 (0.70) | 0.90 (0.93) | 1.37x |
| decode_retinanet: fastpipo_decode_retinanet vs torchvision_postprocess_detections | 800x1088, 163206 anchors x 91 classes, 4493 after NMS (uncapped) | 27.81 (28.21) | 113.46 (115.45) | 4.08x |
| decode_fcos: fastpipo_decode_fcos vs torchvision_postprocess_detections | 800x1088, 18134 anchors x 91 classes | 15.09 (15.93) | 25.05 (26.17) | 1.66x |
| decode_ssd: fastpipo_decode_ssd vs torchvision_postprocess_detections | 300x300, 8732 anchors x 91 classes | 50.99 (51.80) | 105.61 (106.44) | 2.07x |
| decode_faster_rcnn: fastpipo_decode_faster_rcnn vs torchvision_postprocess_detections | 300 proposals x 91 classes | 2.53 (2.73) | 9.28 (9.55) | 3.67x |
| decode_faster_rcnn: fastpipo_decode_faster_rcnn vs torchvision_postprocess_detections | 1000 proposals x 91 classes | 4.94 (5.09) | 14.53 (14.76) | 2.94x |

- Where the gain is small: the DETR decoders work on 300 queries, where Python overhead dominates (1.2x to 1.3x), and `decode_yolo`
  at `(84, 33600)` with few candidates gains 1.3x (the C++ scan is 1.2 ms of the 2.5 ms; a first run before the NaN/inf check moved to
  C++ measured 1.0x to 1.2x). The large gains are in the dense heads (RetinaNet 3.8x, Faster R-CNN 2.9x to 3.7x, SSD 2.0x), where the
  reference activates and sorts the whole tensor.
- `decode_yolo_obb` is shown at 3,000 spread-out candidates. The rotated NMS compares every candidate with every higher-scored one,
  as Ultralytics does, so its worst case is quadratic. FastPiPo stops at the first `max_det` survivors: with spread-out boxes that is
  milliseconds at any size; with one dense cluster where few boxes survive it took 0.15 s at 3,000 candidates, 1.1 s at 8,000 and
  16.5 s at the default `max_nms=30000` (one run each, same host; Ultralytics took 13.4 s at 8,000 on a loaded host in the
  review). A lower `max_nms` bounds the worst case.
- Scores and boxes of these calls agree with the reference as described in `docs/semantics.md`; the benchmark does not check them
  (the goldens do).
