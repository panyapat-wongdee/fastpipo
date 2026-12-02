# v0.3 step 0: OBB postprocessing cost in supervision

Question: is supervision's oriented-box filter slow enough, next to inference, to justify a C++ OBB path? FastPiPo has no OBB code yet; this measures the reference only.

Setup: Ultralytics `yolo26n-obb` (DOTA-trained, weights not committed) on the 8 DOTA8 images (1024 × 1024 crops of DOTA), two 2×2 mosaics and one 4×4 mosaic of them. Tiles from `fpp.tile_grid(..., 512, overlap_px=102, semantics="supervision")`, imgsz 640, conf 0.1, batch 8, GPU Quadro RTX 8000. Raw per-tile boxes are shifted to image coordinates as `InferenceSlicer` does, then each filter runs on the same boxes, threshold 0.5, IoU, class-aware. Median (p95) in ms over 15 interleaved runs.

Columns: `infer_tiles` is tile inference for the whole image (crop views, batched predict, copy to host); `sv_obb_*` is `Detections.with_nms` / `with_nmm` with `data["xyxyxyxy"]`; `sv_hbb_*` the same calls on the axis-aligned envelopes; `fpp_hbb_*` is FastPiPo on the envelopes with supervision semantics (a different geometry, shown for scale only).

| Image | Size | Tiles | Raw boxes | infer_tiles | sv_obb_nms | sv_obb_nmm | sv_hbb_nms | sv_hbb_nmm | fpp_hbb_nms_sv | fpp_hbb_greedy_nmm_sv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P0861__1024__0___1648 | 1024×1024 | 9 | 295 | 49.9 (52.3) | 293.1 (299.9) | 111.7 (113.3) | 3.4 (3.6) | 17.8 (18.4) | 0.4 (0.4) | 0.3 (0.4) |
| P1053__1024__0___90 | 1024×1024 | 9 | 37 | 51.7 (52.3) | 17.1 (17.5) | 12.2 (12.5) | 0.5 (0.5) | 2.7 (2.9) | 0.2 (0.2) | 0.2 (0.2) |
| P1142__1024__0___824 | 1024×1024 | 9 | 9 | 49.4 (52.1) | 6.4 (9.6) | 4.5 (4.8) | 0.4 (0.4) | 0.9 (1.0) | 0.2 (0.2) | 0.1 (0.2) |
| P1161__1024__3296___1648 | 1024×1024 | 9 | 6 | 45.8 (47.3) | 2.7 (2.9) | 2.7 (2.9) | 0.4 (0.4) | 0.8 (0.9) | 0.1 (0.2) | 0.1 (0.2) |
| P1470__1024__3296___1648 | 1024×1024 | 9 | 8 | 43.1 (47.2) | 3.7 (3.8) | 3.2 (3.4) | 0.4 (0.4) | 1.0 (1.0) | 0.1 (0.2) | 0.1 (0.1) |
| P1571__1024__2976___0 | 1024×1024 | 9 | 8 | 54.4 (57.7) | 6.4 (8.6) | 3.7 (4.0) | 0.4 (0.5) | 1.0 (1.1) | 0.2 (0.2) | 0.1 (0.2) |
| P1580__1024__824___824 | 1024×1024 | 9 | 10 | 54.4 (60.0) | 6.2 (11.4) | 3.8 (4.0) | 0.4 (0.4) | 1.1 (1.1) | 0.2 (0.2) | 0.1 (0.2) |
| P1724__1024__0___824 | 1024×1024 | 9 | 1 | 43.8 (46.9) | 0.8 (1.1) | 0.3 (0.4) | 0.3 (0.4) | 0.3 (0.3) | 0.1 (0.2) | 0.1 (0.2) |
| mosaic2x2_0 | 2048×2048 | 25 | 249 | 134.8 (135.8) | 174.1 (176.1) | 104.0 (105.2) | 2.9 (3.0) | 20.6 (21.4) | 0.4 (0.4) | 0.3 (0.4) |
| mosaic2x2_1 | 2048×2048 | 25 | 21 | 122.5 (125.0) | 8.8 (9.2) | 6.9 (7.3) | 0.4 (0.6) | 2.0 (2.3) | 0.2 (0.2) | 0.2 (0.2) |
| mosaic4x4 | 4096×4096 | 100 | 595 | 492.1 (516.9) | 433.6 (468.9) | 257.2 (267.1) | 12.1 (12.4) | 48.3 (50.1) | 0.6 (0.6) | 0.4 (0.5) |

## Findings

- supervision's OBB filter is often slower than inference. At 295 raw boxes, `with_nms` takes 293 ms against 50 ms of inference. On the 4×4 mosaic (595 boxes) it takes 434 ms against 492 ms. The OBB path loops over envelope-overlapping pairs in Python (`_oriented_box_pair_intersections` with `_intersect_convex_convex`), so it is 20–90× slower than the same call on envelopes.
- On images with few boxes (≤ 10) the OBB filter still costs 3–6 ms, around 10% of inference.
- Box counts are low: DOTA8 holds sparse scenes, and dense DOTA scenes (harbors, parking lots) give more boxes, so these numbers understate the cost.
- Conclusion: a C++ OBB path matching supervision is worth building (v0.3). The size of the end-to-end gain must be measured on denser DOTA images once it exists.

Data license: DOTA images and annotations (DOTA8 is a subset) are for academic use only (https://captain-whu.github.io/DOTA/dataset.html); they are used here for benchmarking and are not redistributed. Dataset: Xia et al., "DOTA: A Large-Scale Dataset for Object Detection in Aerial Images", CVPR 2018.

Limits: single machine, 11 images, one small model. Not final numbers.

Machine: Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz (64 logical CPUs), Linux-5.4.0-216-generic-x86_64-with-glibc2.31, Python 3.12.16, torch threads 1. Libraries: supervision 0.32.3, ultralytics 8.4.222, torch 2.7.1+cu118, numpy 2.5.4, fastpipo 0.2.0.

Reproduce: download `yolo26n-obb.pt` and `dota8.zip` from the Ultralytics assets releases, then `python benchmarks/python/obb_step0.py --data <dota8 dir> --model <weights>`.
