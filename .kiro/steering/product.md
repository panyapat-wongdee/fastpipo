# Product: FastPiPo

FastPiPo (Fast Pre/Post-processing) is a C++17 library with Python bindings for pre/post-processing of deployed vision models. The first target is merging detections from tiled inference (NMS, NMM, greedy NMM), integrated with SAHI and supervision. The full speedup needs a one-line change in user code; a drop-in SAHI backend exists for compatibility.

Everything in the repo is written in English only. The decision log is `docs/decisions.md`; treat it as binding. When a decision changes, add a row there instead of silently diverging. The developer keeps a private planning document outside the repository; never add it, or quote its personal sections, to the repo.

## Selling point

- Position (decided after spike step 0): array-native merging for tiled detection on GPU. Per-tile model outputs are shifted to full-image coordinates and merged with greedy NMM that matches SAHI exactly, returning arrays without creating Python objects.
- The drop-in SAHI postprocess backend is a compatibility layer, not the headline. Measured on day 2 (GPU, imgsz 640, batch 8, vs SAHI+numba): drop-in 1.06–1.31×, array-native 1.11–1.66× (1.66× densest image, 1.51× 2×2 mosaic). State the limit: the gain is large only for dense images with fast inference; at imgsz 1280 batch 1 it is 1.16–1.22×.
- supervision users (v0.1, measured 1 Dec 2026): `InferenceSlicer(overlap_filter=NONE)` + `fastpipo.supervision` is 1.5–4.2× faster end to end than the slicer's own filter on dense VisDrone images (8.3× for NMS on the 4×4 mosaic) and 1.01–1.47× on sparse ones, because supervision's filter is slow Python, not because the core differs from the SAHI case.
- Soft-NMS and weighted box fusion (v0.4, measured 2 Dec 2026, `benchmarks/results/v0.4/README.md`): `fastpipo.ensemble_boxes` is a drop-in for the six HBB functions of ensemble-boxes 1.0.11 and returns the same bits: WBF 5–15×, soft-NMS 9–19×, NMW up to 600× (the reference is quadratic), NMS 1.7–4× faster at the post-processing level; supervision's soft-NMS and WBF 10–133×. End to end the gain is small unless boxes are many: a three-pass TTA on dense VisDrone images is 1.2–1.45× faster, `InferenceSlicer(NONE)` + `with_soft_nms` 1.4–5× and + WBF 2.5–4.9×. Say so; there was no speed gate for v0.4.
- Rotated and quadrangle fusion and oriented soft-NMS (v0.5, measured 4 Dec 2026, `benchmarks/results/v0.5/README.md`): `fastpipo.ensemble_boxes.weighted_boxes_fusion_rotated` and `_quadrangle` return the bits of ensemble-boxes 1.0.11 (for distinct weighted scores; ties follow FastPiPo's rule), 9–36× and 22–71× faster at 1,000–10,000 boxes (about half of the remaining time is the NumPy calls that must stay in NumPy for exactness); oriented `with_soft_nms` 300–700× faster than supervision's. End to end, a three-pass TTA on dense DOTA images is 1.7–4.2× (rotated) and 2.8–10.7× (quadrangle) faster, 1.1× where whole-image inference finds few boxes, and `InferenceSlicer(NONE)` + `with_soft_nms` 1.5–35×. Say so; there was no speed gate for v0.5.
- SAHI PR #1524 (transitive NMM merge) is available as `recheck_match=False`; the default stays SAHI 0.14.1.
- Target users: GPU inference on dense scenes (≥ ~1,000 raw boxes per image) or large images, and batch jobs.
- Do not pitch "fast NMS". powerboxes already has R-tree NMS 3–4× faster than SAHI numba. NMS exists for completeness only.
- Do not pitch CPU or edge speed. On CPU, postprocessing is ≤ 1.5% of total time. aarch64 wheels are a support claim only; ARM numbers come from cloud ARM runners and must be labeled "ARM server, not an edge device".

## Scope

- In scope: NMS / NMM / greedy NMM on HBB and OBB, soft-NMS (HBB and OBB), weighted box fusion (supervision and ensemble-boxes rules) and NMW on HBB, rotated and quadrangle fusion (ensemble-boxes rule), the `fastpipo.ensemble_boxes` drop-in, IoU and IoS metrics, spatial grid index, tile utilities, Python bindings, SAHI and supervision adapters.
- Cuttable: fused CPU preprocessing (letterbox + normalize + BGR→RGB + HWC→CHW, AVX2/NEON). Never block other work on it.
- Not in v1: instance masks, keypoints/pose (may be revisited later if still wanted), classification, running inference, GPU kernels. Do not add these without being asked.

## Roadmap

- Spike (decision gate): step 0 and days 1 and 2 are done and the gate passed (`benchmarks/results/step0/README.md`, `benchmarks/results/spike_day2/README.md`); continuing to v0.1 is the developer's decision. Day 1: greedy NMM (sahi mode) with a grid, minimal bindings, golden tests vs SAHI. Day 2: array-native merge path with tile offsets, minimal SAHI adapter, three-level benchmarks, supervision `InferenceSlicer` measurement.
- Gate: golden tests 100% match; level-2 full postprocess ≥ 2× faster than warmed-up SAHI numba at 1,000+ boxes on real/seam sets and no slower on the clustered set; level-3 array-native path ≥ 1.3× faster end-to-end than SAHI+numba on the densest step 0 image and the 2×2 mosaic (GPU, imgsz 640, batch 8, conf 0.1).
- v0.1 (spec `.kiro/specs/v0.1-core/`; **implemented as 0.1.0 (30 Nov – 1 Dec 2026); CI runs for the first time on the developer's push**): HBB NMS/NMM/greedy NMM, supervision mode, multi-level grid, `merge_tiles` for all methods, SAHI drop-in classes, supervision adapter, golden/property/C++ tests, initial CI · v0.2 (spec `.kiro/specs/v0.2-tiles/`; **released as 0.2.0 (2 Dec 2026)**): `tile_grid`, `crop_tiles`, `Tiles`, `merge_tiles` accepts `Tiles`, musllinux wheels · v0.3 (spec `.kiro/specs/v0.3-obb/`; **implemented as 0.3.0 (2 Dec 2026), CI and release by the developer**): `nms` and `greedy_nmm` on OBB `(N, 4, 2)` with supervision semantics, bit-exact with supervision 0.32.3, `merge_tiles` and the supervision adapter on OBB; `semantics="sahi"` and `nmm` raise; benchmarks `benchmarks/results/v0.3/` · v0.4 (spec `.kiro/specs/v0.4-soft-nms-wbf/`; **implemented as 0.4.0 (2 Dec 2026), release held with 0.3.0 until the developer approves**): `fpp.soft_nms`, `fpp.weighted_boxes_fusion` (also the experimental seed clustering), `fpp.non_maximum_weighted`, `fastpipo.ensemble_boxes` (the 6 HBB functions of ensemble-boxes 1.0.11, bit for bit; the 4 others forward to the installed package), supervision soft-NMS/WBF adapters, `merge_tiles(method="soft_nms"|"wbf")`; benchmarks `benchmarks/results/v0.4/` · v0.5 (spec `.kiro/specs/v0.5-oriented-fusion/`; **implemented as 0.5.0 (4 Dec 2026), release held with 0.3.0 and 0.4.0 until the developer approves**): `weighted_boxes_fusion_rotated` and `_quadrangle` in `fastpipo.ensemble_boxes` (bit for bit, own polygon rule, Python-driven stepwise C++ state), oriented soft-NMS (`fpp.soft_nms` and `merge_tiles` on corners, `with_soft_nms`, `oriented_box_soft_non_max_suppression`); benchmarks `benchmarks/results/v0.5/` · v0.6 3D and 1D WBF (new geometries, scope extension) · v0.7 fused preprocessing (cuttable) · v0.8 upstream work with SAHI and supervision · v1.0 wheels, docs, benchmark page.
- Principle: correctness before speed.

## Naming

- Prose, README title, docs: **FastPiPo**. Package, repo, import, C++ namespace, CMake target: **fastpipo** (`fastpipo::fastpipo`). Import alias: `fpp`.
- Never write Fastpipo, FastPipo, or FASTPIPO. Never put "sahi" or "yolo" in the project name.

## Scope discipline

Keep changes scoped to the current spec, avoid speculative work, and leave the repo maintainable without Kiro: tests, CI, reproducible benchmarks, and a decision log.
