# v0.13 decoding benchmarks

Record only: v0.13 has no speed gate (equality with the reference post-processing is the gate, see `tests/python/golden/`).
Speed is a by-product. Single-machine numbers on synthetic tensors, not final.

- Script: `benchmarks/python/bench_decode.py` (`--part kernel`, `--part full`); tables from
  `benchmarks/python/summarize_v0_13.py`. Data: `decode.json`.
- Code measured: commit `8fd3182` (`git_dirty: false` in the JSON). Measured on 8 Dec 2026.
- Machine: Intel Xeon Gold 5218 @ 2.30 GHz (AVX2 and AVX-512; 64 logical CPUs, shared host, load average 3 to 5), Linux 5.4,
  Python 3.12.16, NumPy 2.5.5, torch 2.11.0 (CPU), torchvision 0.26.0, transformers 5.26.0, Ultralytics 8.4.222. FastPiPo is
  single-threaded; torch runs with 1 thread (`--threads 1`, `OMP_NUM_THREADS=1`).
- Protocol: median (p95) in ms, 10 repeats after 2 warm-ups, variants interleaved. The host is shared, so p95 can sit above the
  median. The reference gets torch tensors built outside the timed region; FastPiPo gets the NumPy arrays and includes its own
  input checks (a finite scan of every raw array) in the time.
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
| yolo_score_scan: fastpipo_scan_best_class vs torch_amax_transpose_max | (84, 8400) float32 | 0.32 (0.35) | 0.92 (0.96) | 2.90x |
| yolo_score_scan: fastpipo_scan_multi_label vs torch_amax_transpose_max | (84, 8400) float32 | 0.34 (0.35) | 0.92 (0.96) | 2.73x |
| yolo_score_scan: fastpipo_scan_best_class vs torch_amax_transpose_max | (84, 33600) float32 | 1.17 (1.19) | 2.85 (2.89) | 2.44x |
| yolo_score_scan: fastpipo_scan_multi_label vs torch_amax_transpose_max | (84, 33600) float32 | 1.20 (1.25) | 2.85 (2.89) | 2.38x |
| nms_rule: fastpipo_tv_nms vs torchvision_nms | 2000 boxes | 3.46 (3.66) | 8.91 (9.11) | 2.57x |
| nms_rule: fastpipo_tv_nms vs torchvision_nms | 10000 boxes | 66.83 (89.15) | 232.77 (240.50) | 3.48x |
| sigmoid_topk_level: fastpipo_scan_topk_sigmoid vs torch_sigmoid_threshold_topk | (30000, 91) | 3.31 (3.34) | 15.60 (15.83) | 4.72x |
| sigmoid_topk_level: fastpipo_scan_topk_sigmoid vs torch_sigmoid_threshold_topk | (120000, 91) | 11.79 (13.90) | 79.32 (81.12) | 6.73x |

- The YOLO scan reads the `(C, A)` block in place; the torch line is the reference's own first steps (`amax`, the transpose, the
  candidate gather and `max`). `tv_nms` is torchvision's rule reimplemented: with the vectorizable loop compiled for speed it is
  2.6x to 3.5x faster than `torchvision.ops.nms` on random boxes with few suppressions. `scan_topk` activates, thresholds and cuts a
  `(rows, classes)` matrix without building the activated array.

## Full decoder calls

| what | case | FastPiPo | reference | speedup |
| --- | --- | ---: | ---: | ---: |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 8400) default, 89 candidates | 0.91 (0.95) | 1.38 (1.43) | 1.52x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 8400) multi_label, 89 candidates | 0.93 (0.96) | 1.44 (1.47) | 1.54x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 8400) default, 674 candidates | 1.46 (1.51) | 2.47 (2.55) | 1.70x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 8400) multi_label, 674 candidates | 1.47 (1.60) | 2.54 (2.61) | 1.73x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 33600) default, 340 candidates | 3.46 (4.02) | 3.37 (4.93) | 0.97x |
| decode_yolo: fastpipo_decode_yolo vs ultralytics_non_max_suppression | (84, 33600) multi_label, 340 candidates | 3.03 (4.30) | 3.56 (4.82) | 1.17x |
| decode_yolo_obb: fastpipo_decode_yolo_obb vs ultralytics_non_max_suppression_obb | (20, 3000) | 1.08 (1.11) | 3.16 (3.29) | 2.91x |
| decode_detr: fastpipo_decode_detr vs transformers_DetrImageProcessor | 300 queries, 92 logits | 0.54 (0.56) | 0.63 (0.75) | 1.17x |
| decode_detr_topk: fastpipo_decode_detr_topk vs transformers_RTDetrImageProcessor | 300 queries, 80 classes | 0.67 (0.71) | 0.90 (0.95) | 1.34x |
| decode_retinanet: fastpipo_decode_retinanet vs torchvision_postprocess_detections | 800x1088, 163206 anchors x 91 classes, 4493 after NMS (uncapped) | 30.05 (32.15) | 114.90 (127.46) | 3.82x |
| decode_fcos: fastpipo_decode_fcos vs torchvision_postprocess_detections | 800x1088, 18134 anchors x 91 classes | 16.53 (17.12) | 26.18 (34.33) | 1.58x |
| decode_ssd: fastpipo_decode_ssd vs torchvision_postprocess_detections | 300x300, 8732 anchors x 91 classes | 52.31 (60.53) | 105.87 (115.96) | 2.02x |
| decode_faster_rcnn: fastpipo_decode_faster_rcnn vs torchvision_postprocess_detections | 300 proposals x 91 classes | 2.51 (2.59) | 9.18 (9.50) | 3.65x |
| decode_faster_rcnn: fastpipo_decode_faster_rcnn vs torchvision_postprocess_detections | 1000 proposals x 91 classes | 5.25 (5.59) | 15.24 (16.42) | 2.90x |

- Where the gain is small or absent: `decode_yolo` at `(84, 33600)` with few candidates is a tie with Ultralytics (0.97x and
  1.17x on two runs of the same case; the finite scan of the 2.8 million inputs costs 0.7 ms of the 3.5 ms), and the DETR decoders
  work on 300 queries, where Python overhead dominates (1.2x to 1.3x). The large gains are in the dense heads (RetinaNet 3.8x,
  Faster R-CNN 2.9x to 3.7x, SSD 2.0x), where the reference activates and sorts the whole tensor.
- `decode_yolo_obb` is shown at 3,000 spread-out candidates. The rotated NMS compares every candidate with every higher-scored one,
  as Ultralytics does, so its worst case is quadratic. FastPiPo stops at the first `max_det` survivors: with spread-out boxes that is
  milliseconds at any size; with one dense cluster where few boxes survive it took 0.15 s at 3,000 candidates, 1.1 s at 8,000 and
  16.5 s at the default `max_nms=30000` (one run each, same host; Ultralytics took 13.4 s at 8,000 on a loaded host in the
  review). A lower `max_nms` bounds the worst case.
- Scores and boxes of these calls agree with the reference as described in `docs/semantics.md`; the benchmark does not check them
  (the goldens do).
