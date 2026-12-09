# Claim inventory for the v0.17 port (temporary; moves into `benchmarks/README.md` in Task 11)

Every speed number or measured share that `README.md`, `.kiro/steering/product.md` ("Selling point") and `CHANGELOG.md`
state, the old result that backs it, the old script that produced it, and the benchmark that will reproduce it.
"Limit" marks a row that bounds a headline number and must stay on the page. Line numbers are from commit `4feadc5`.
Old results are in git at `4feadc5` (`benchmarks/results/<dir>/`, `benchmarks/python/`).

Level: K kernel, P full postprocess, E end to end.

## Merge and tiling

| # | Claim (where) | Old result (rows) | Old command | Target benchmark | Level | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Greedy NMM postprocess, drop-in vs SAHI numba, N ≥ 1,000: 5.5×–16.5× (README 21, Performance table; product.md "Measured on day 2") | `spike_day2/level12.json`, `v0.1/level12.json` (synthetic and `real_*` sets, IoS 0.5) | `bench_postprocess.py --methods greedy_nmm nms nmm supervision` | `merge.greedy_nmm.synthetic`, `merge.greedy_nmm.real` | P (K for the grouping kernel) | |
| 2 | Array-native end to end 1.66× densest image, 1.51× 2×2 mosaic, 1.11–1.18× median-density and 1920×1080, GPU imgsz 640 batch 8 conf 0.1 (README 23 and table; product.md) | `spike_day2/level3_img640_bs8_conf0.1.json` | `bench_end_to_end.py --gate` and `array_native_sliced.py` (via `run_day2.sh`) | `tiling.sliced_sahi.imgsz640_bs8` | E | median-density and 1920×1080 rows |
| 3 | Same, imgsz 1280 batch 1 conf 0.25: 1.16–1.22× (README table, Limits; product.md) | `spike_day2/level3_img1280_bs1_conf0.25.json` | `bench_end_to_end.py` | `tiling.sliced_sahi.imgsz1280_bs1` | E | yes |
| 4 | SAHI drop-in classes only, end to end 1.06–1.31× (README table; product.md) | same two files (`sahi_adapter` variant) | same | same two benchmarks (variant `sahi_adapter`) | E | yes |
| 5 | "vs auto" (SAHI auto backend) as a separate labeled number (tech.md rule) | same files (`sahi_auto` variant) | same | same two benchmarks (variant `sahi_auto`) | E | yes |
| 6 | supervision `InferenceSlicer(NONE)` + `fastpipo.supervision`: 1.5–4.2× dense, 8.3× NMS on the 4×4 mosaic, 1.01–1.47× sparse (README table; product.md; CHANGELOG) | `v0.1/supervision_level3.json` | `bench_supervision.py --with-fastpipo` | `tiling.inference_slicer.supervision` | E | sparse rows |
| 7 | NMS: FastPiPo 1.3×–6× faster than powerboxes `rtree_nms` from 1,000 boxes; powerboxes faster below ~500; powerboxes 3–4× faster than SAHI numba NMS (README Limits; product.md) | `v0.1/level12.json` (`nms` method rows) | `bench_postprocess.py --methods nms` | `merge.nms.synthetic` (variants: SAHI numba, powerboxes, torchvision `batched_nms` labeled a different algorithm) | P | yes |
| 8 | Tile cutting 0.1–0.3 ms per image, "not where the time goes" (README 164) | `v0.2/tiling.json` | `bench_tiling.py` | `tiling.tile_grid_crop` | P | |
| 9 | Phase 2 cost: 0.07–0.5 ms more per `merge_tiles` call, 2–4% for the drop-in (CHANGELOG 560) | `v0.1/level12.json` (first run section of `v0.1/README.md`; `real_*` sets) | `bench_postprocess.py` | covered by `merge.greedy_nmm.real` (the `merge_tiles` call against `core` only) | P | |
| 10 | CPU: post-processing ≤ 1.5% of total time (README Limits; product.md) | `step0/*_cpu8.json` | `step0_end_to_end.py` (CPU) | **not ported** (step 0 time share; the statement is the rule "do not pitch CPU speed"); the README sentence stays with a pre-v0.17 note | E | yes |

## Oriented boxes (v0.3)

| # | Claim | Old result | Old command | Target benchmark | Level | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | Core grouping vs supervision's 27×–1,720×, 6 to 2,989 raw boxes (README OBB table) | `v0.3/obb.json` | `bench_obb.py --repeats 11 --e2e-repeats 7` | `obb.kernel` | K | |
| 12 | `with_nms` 247×–1,261×, `with_nmm` 16×–41× (README OBB table) | `v0.3/obb.json` | same | `obb.postprocess` | P | |
| 13 | End to end NMS 7.7×–37.8×, NMM 4.7×–11.2× on 4 dense DOTA-v1.0 val images; 1.5×–2.0× on 2 images with 189 and 363 tiles; 1.0×–1.3× on sparse DOTA8 (README; product.md) | `v0.3/obb.json` | same | `obb.e2e.dense_val`, `obb.e2e.many_tiles`, `obb.e2e.sparse_dota8` | E | many-tiles and sparse rows |

## Soft-NMS and fusion (v0.4–v0.6)

| # | Claim | Old result | Old command | Target benchmark | Level | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| 14 | `fastpipo.ensemble_boxes` WBF 5–20×, soft-NMS 8.5–19×, NMS 1.6–4×, NMW 11×–680×, experimental WBF 1.6–10× (README 25, table; product.md; CHANGELOG) | `v0.4/v0_4.json` | `bench_v0_4.py --repeats 11 --e2e-repeats 7` | `fusion.hbb.postprocess` (K rows in `fusion.hbb.kernel`) | P, K | NMW "reference is quadratic" |
| 15 | supervision soft-NMS 10×–131×, WBF 34×–86× array functions (README table) | same | same | `fusion.hbb.supervision` | P | several-minutes note at 20,000 boxes |
| 16 | TTA end to end 1.2×–1.45× (README 27 and table; product.md) | same | same | `fusion.hbb.e2e_tta` | E | yes ("small unless boxes are many") |
| 17 | `InferenceSlicer(NONE)` + `with_soft_nms` 1.4×–4.8×, + WBF 2.7×–5.3× (README table; product.md) | same | same | `fusion.hbb.e2e_slicer_soft_nms`, `fusion.hbb.e2e_slicer_wbf` | E | |
| 18 | Rotated WBF 9×–36×, quadrangle 20×–64×, 1,000–10,000 boxes (README 29, v0.5 table) | `v0.5/v0_5.json` | `bench_v0_5.py` | `fusion.rotated.postprocess`, `fusion.quad.postprocess` | P | |
| 19 | Oriented `with_soft_nms` 310×–690× vs supervision's (README 30) | same | same | `fusion.oriented_soft_nms.postprocess` | P | |
| 20 | TTA end to end on dense DOTA: rotated 1.9×–4.2×, quadrangle 3.0×–10.5×; one large image with 276 boxes 1.0×/1.1× (README v0.5 table; product.md) | same | same | `fusion.rotated.e2e_tta`, `fusion.quad.e2e_tta` | E | the 276-box image |
| 21 | Oriented `InferenceSlicer(NONE)` + `with_soft_nms` 1.5×–36× (1.5–2× where slicer inference takes 0.9–1.6 s) (README v0.5 table) | same | same | `fusion.oriented_soft_nms.e2e_slicer` | E | slow-inference rows |
| 22 | 3D / 1D WBF drop-in 20×–246× / 31×–193×; native 25×–212× / 41×–185× (README v0.6 table; product.md) | `v0.6/v0_6.json` | `bench_v0_6.py --skip-e2e` (synthetic) | `fusion.nd.postprocess` | P | |
| 23 | 1D end to end: ActionFormer on THUMOS14, 12,000 candidates, 7.9×–9.4× (README; product.md) | same | `bench_v0_6.py --only 1d --actionformer <clone>` | `fusion.nd.e2e_1d_thumos14` | E | |
| 24 | 3D end to end: MONAI lung nodule on LUNA16 flip TTA, no measurable gain (fusion 5–21 ms of 8–34 s); dense setting 1,200 boxes: reference fusion 358–442 ms, ≤ a few percent (README; product.md) | same | `bench_v0_6.py --only 3d` | `fusion.nd.e2e_3d_luna16` (bundle and dense settings) | E | yes (headline limit) |

## Preprocessing, masks, pose, Ultralytics tiling

| # | Claim | Old result | Old command | Target benchmark | Level | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| 25 | Preprocessor: kernel 10×–23×, full call 2.6×–7.9× vs the NumPy chain, 1.3×–2.1× vs `cv2.dnn.blobFromImages` (README 35; CHANGELOG 361) | `v0.7/preprocess.json` | `bench_preprocess.py` | `preprocess.kernel`, `preprocess.full` | K, P | `ResizeCrop(256, 224)` 0.93×–1.05× rows (keep) |
| 26 | `resize_masks(output="crop")` 25×–46× faster than dense decode on small masks (README 370; CHANGELOG 142) | `v0.12/masks_window.json` | `bench_masks.py --part window` | `masks.window` | K | |
| 27 | Mask SAHI drop-in about 1.05×; slicer with `compact_masks=True` end to end equal (README 404) | `v0.8/masks_e2e*.json` | `bench_masks.py --part e2e` | `masks.e2e` | E | yes |
| 28 | Top-down pose: `decode_simcc` on par with rtmlib (0.9–1.1×); transformers ViTPose rule 2.0–2.7×; RTMO NMS and decode 3–7×; crop and normalize 1.8–2.8× vs rtmlib, 5–7× vs transformers (README 538; CHANGELOG 36–45) | `v0.15/top_down.json` | `bench_top_down.py` | `top_down.full`, `top_down.kernel` | K, P | "on par" rows |
| 29 | Gaussian kernel 4× faster than scipy's (CHANGELOG 45) | `v0.15/top_down.json` (`gaussian_reflect` rows) | same | `top_down.kernel` | K | |
| 30 | Ultralytics: merge 2–40 ms of a 0.36–3.5 s `predict`, swapping gave 0.97×–1.02× on VisDrone mosaics (README 559; CHANGELOG 20; product.md) | `v0.16/ultralytics_tiles_mosaic.json`, `_cpu.json` | `bench_ultralytics_tiles.py --part mosaic` | `ultralytics.e2e_mosaic` | E | yes (headline limit) |
| 31 | Ultralytics merge 30–65× faster on synthetic scenes with 12–14% cut boxes: 1.6 ms vs 94 ms at 1,600 rows (README 561) | `v0.16/ultralytics_tiles.json` (`merge` rows) | `bench_ultralytics_tiles.py --part merge` | `ultralytics.merge.synthetic` | P | synthetic only |
| 32 | Seam survivors under OKS counted on synthetic skeletons (README 502; CHANGELOG 80) | `v0.14/keypoints.json` (`seam` rows) | `bench_keypoints.py --part seam` | `keypoints.seam` | count, not a time | |

## Not ported, with the reason

| What | Where it was | Reason |
| --- | --- | --- |
| AVX2 loops 3.7× (mask resize), 2.0× and 1.6× (pack), 2.2× resize (CHANGELOG 168, 321) | CI log of `bench_simd.py` | stays a tool: `tools/bench_simd.py`, run by the Windows CI job; not part of the suite |
| NMM grid 18.5 ms vs 54.6 ms (CHANGELOG 576) | `v0.1/grid_*.json`, `bench_grid.py` | grid before/after comparison, excluded by design; a changelog entry about v0.1 history |
| Array-native stage breakdown, spike gate rows, step 0 time shares, `conf` 0.001 runs | `array_native_sliced.py --breakdown`, `run_day2.sh`, `step0/` | answered questions, in the decision log |
| `decode` and `keypoints` kernel/full timings | `v0.13/`, `v0.14/` | no user-facing text cites them (README and CHANGELOG state bit-exactness, not speed); not ported; the seam count (row 32) is |
| Reference probes (`probe_*`, `obb_step0.py`, `v0_*_step0.py`) | `benchmarks/python/` | CI probes become tests in Task 10; the rest are deleted |
