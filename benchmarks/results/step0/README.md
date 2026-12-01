# Spike step 0: end-to-end breakdown of SAHI sliced inference

> Note: references to "the plan" and its sections (§) point to the developer's planning document, which is not published. Its technical decisions are in `docs/decisions.md` and the merge rules in `docs/semantics.md`.

Measured 30 Nov 2026 with `benchmarks/python/run_step0.sh`. Raw data is in the JSON files in this directory.

There are two rounds:

- **Round 1** used a COCO-pretrained model. It found few objects, so box counts stayed below the gate's 1,000+ range.
- **Round 2** used a VisDrone-fine-tuned model plus mosaics that stand in for large aerial images. These are the numbers to decide on.

## Setup

| Item | Value |
| --- | --- |
| Images | VisDrone2019-DET-val: `0000295_02000_d_0000031` (1360×765, densest, 341 annotated objects), `0000129_02411_d_0000138` (1920×1080, densest at this size, 190), `0000333_02157_d_0000012` (1360×765, median density, 68) |
| Mosaics (round 2) | `make_mosaic.py` grids of the densest 1360×765 val images: 2×2 = 2720×1530 (1,247 annotated objects), 4×4 = 5440×3060 (3,717). All pixels are real; only the seams between source images are artificial. Most source images are frames from the same sequence (`0000295`) |
| Models | Round 1: `yolo26n.pt` (COCO, inference at 640). Round 2: [dronefreak/visdrone-yolo26n](https://huggingface.co/dronefreak/visdrone-yolo26n) (VisDrone-fine-tuned, trained at imgsz 1280; AGPL-3.0, downloaded for timing only and not in the repo) |
| SAHI call | `get_sliced_prediction`, slice 512, overlap 0.2, `perform_standard_pred=True`, GREEDYNMM / IOS / 0.5 / class-aware |
| Runs | 3 warm-up + 20 timed calls per image (CPU round 2: 1 + 5); postprocess breakdown 3 warm-up + 30 timed calls |
| Machine | Intel Xeon Gold 5218 (64 logical CPUs), Quadro RTX 8000 (GPU0), Linux. Shared machine: load average 4.5–11 during runs, other processes on GPU0 |
| Software | Python 3.12, sahi 0.14.1, ultralytics 8.4.222, torch 2.7.1+cu118, torchvision 0.22.1, numpy 2.5.4, numba 0.68.1 |
| CPU runs | 8 torch threads, `CUDA_VISIBLE_DEVICES=""` so SAHI's auto backend resolves as it would for a CPU-only user |

Time categories:

- `inference` is the model forward passes.
- `convert` is SAHI building `ObjectPrediction` objects from the model output.
- `other` is the rest of SAHI's prediction loop (shifting to full-image coordinates, filtering, building lists).
- `postprocess` is `GreedyNMMPostprocess.__call__`.

Shares use means so the parts add up to 100%.

## Round 1: COCO-pretrained model

| Config | Image | Boxes into postprocess | Total | Postprocess share |
| --- | --- | --- | --- | --- |
| GPU, conf 0.25, batch 1 | densest / 1920×1080 / median | 147 / 135 / 13 | 111–196 ms | 6.0% / 3.2% / 1.5% |
| GPU, conf 0.1, batch 8 | densest / 1920×1080 / median | 268 / 231 / 50 | 64–123 ms | 14.0% / 8.0% / 6.1% |
| CPU 8 threads | densest / 1920×1080 / median | 147 / 135 / 13 | 0.77–1.5 s | 0.2–0.4% |

The COCO model finds far fewer objects than VisDrone annotates. On the densest image it reports 147 raw boxes against 341 annotated objects. Round 1 therefore understates realistic box counts.

## Round 2: VisDrone-fine-tuned model

### Share of end-to-end time

| Config | Image | Boxes into postprocess | Total (mean) | Inference | Postprocess | Postprocess share | All non-inference share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPU, imgsz 1280, conf 0.25, batch 1 | densest | 796 | 160 ms | 121 ms | 22 ms | 14.0% | 24.5% |
| | 1920×1080 | 488 | 239 ms | 213 ms | 16 ms | 6.5% | 10.8% |
| | median | 202 | 133 ms | 120 ms | 8 ms | 6.2% | 10.1% |
| | mosaic 2×2 | 1,952 | 510 ms | 407 ms | 49 ms | 9.6% | 20.1% |
| | mosaic 4×4 | 4,938 | 2,287 ms | 2,006 ms | 156 ms | 6.8% | 12.3% |
| GPU, imgsz 1280, conf 0.1, batch 8 | densest | 1,244 | 226 ms | 149 ms | 42 ms | 18.5% | 33.8% |
| | mosaic 2×2 | 2,910 | 610 ms | 442 ms | 92 ms | 15.1% | 27.6% |
| | mosaic 4×4 | 7,867 | 2,067 ms | 1,654 ms | 197 ms | 9.5% | 20.0% |
| GPU, imgsz 640, conf 0.1, batch 8 | densest | 1,309 | 123 ms | 56 ms | 34 ms | 27.4% | 54.5% |
| | 1920×1080 | 611 | 135 ms | 104 ms | 19 ms | 14.3% | 22.6% |
| | median | 210 | 73 ms | 60 ms | 8 ms | 11.1% | 17.4% |
| | mosaic 2×2 | 3,161 | 368 ms | 189 ms | 131 ms | 35.6% | 48.7% |
| | mosaic 4×4 | 8,457 | 1,205 ms | 713 ms | 217 ms | 18.0% | 40.8% |
| CPU 8 threads, imgsz 1280, conf 0.25 | densest | 796 | 2.4 s | 2.36 s | 29 ms | 1.2% | 1.9% |
| | mosaic 2×2 | 1,952 | 5.4 s | 5.30 s | 82 ms | 1.5% | 2.5% |

On GPU, the auto backend is torchvision in every run. The first run of the imgsz 1280 / batch 8 config showed inference times 10–30× higher than expected, with p95 up to 24 s, most likely from other jobs on the shared GPU0. Its postprocess times were normal. That config was rerun on its own, and the table shows the rerun.

### Postprocess breakdown (median, ms)

| Config / image | Backend | to_numpy | kernel | merge | full |
| --- | --- | --- | --- | --- | --- |
| imgsz 640, densest (N=1,309) | numba | 4.0 | 2.6 | 22.0 | 28.8 |
| | torchvision (auto) | 4.4 | 11.3 | 23.5 | 39.8 |
| imgsz 640, mosaic 2×2 (N=3,161) | numba | 11.3 | 9.1 | 45.7 | 67.9 |
| | torchvision (auto) | 11.4 | 32.0 | 48.7 | 93.9 |
| imgsz 640, mosaic 4×4 (N=8,457) | numba | 34.5 | 56.1 | 120.0 | 221.5 |
| | torchvision (auto) | 32.3 | 66.7 | 118.0 | 220.3 |
| imgsz 1280 batch 1, median image (N=202) | numba | 0.6 | 0.5 | 3.1 | 4.1 |
| | torchvision (auto) | 0.6 | 4.4 | 3.1 | 8.0 |

### End-to-end ceilings

These are upper bounds that assume FastPiPo's own compute time is zero:

- **Ceiling A (drop-in postprocess):** replace kernel + merge, but keep SAHI's `ObjectPrediction` input (`to_numpy` stays).
- **Ceiling B (array-native path):** also remove `convert` and `other`, meaning model output goes to merged full-image arrays with no Python objects.

The "vs numba" columns compare against the same run with `set_postprocess_backend("numba")`.

| Config / image | N | A vs auto | A vs numba | B vs auto | B vs numba |
| --- | --- | --- | --- | --- | --- |
| imgsz 1280 batch 1, densest | 796 | 1.14× | 1.10× | 1.32× | 1.27× |
| imgsz 1280 batch 1, mosaic 2×2 | 1,952 | 1.09× | 1.07× | 1.25× | 1.22× |
| imgsz 1280 batch 8 conf 0.1, densest | 1,244 | 1.19× | 1.15× | 1.51× | 1.45× |
| imgsz 1280 batch 8 conf 0.1, mosaic 2×2 | 2,910 | 1.15× | 1.11× | 1.38× | 1.33× |
| imgsz 640 batch 8 conf 0.1, densest | 1,309 | 1.32× | 1.27× | 2.19× | 2.10× |
| imgsz 640 batch 8 conf 0.1, mosaic 2×2 | 3,161 | 1.48× | 1.23× | 1.94× | 1.61× |
| imgsz 640 batch 8 conf 0.1, mosaic 4×4 | 8,457 | 1.18× | 1.18× | 1.68× | 1.69× |
| CPU, any image | 202–1,952 | ≤1.01× | ≤1.01× | ≤1.03× | ≤1.02× |

## Findings

1. **Realistic box counts reach the gate's range.** With the VisDrone-fine-tuned model, single images send 200–1,300 boxes into postprocessing, and the mosaics send 2,000–8,500. Round 1's counts were an artifact of the COCO model.
2. **On GPU, postprocessing is 6–36% of total time and all non-inference work is 10–55%.** The share is highest with a fast inference setting (imgsz 640, batched slices). It is lowest on the 4×4 mosaic at batch 1, where inference dominates.
3. **CPU inference is not a target.** Postprocessing stays at or below 1.5%, and every ceiling is at most 1.03×.
4. **SAHI's own Python objects cost about as much as the merge in dense cases.** In the imgsz 640 runs, `convert` + `other` was 33 ms against 34 ms of postprocessing on the densest image, 47 vs 131 ms on the 2×2 mosaic, and 270 vs 217 ms on the 4×4 mosaic. Inside postprocessing, `_apply_merge` is 53–78% of the numba full time. The kernel is 8–13% below ~3,000 boxes and 21–28% at 5,000–8,500.
5. **SAHI's auto backend is a weak baseline on GPU.** From 200 to 5,000 boxes, torchvision is 1.3–2.0× slower than numba for the full postprocess. At ~8,000 boxes they are about equal. Part of the "vs auto" gain is already available to users with one line, `set_postprocess_backend("numba")`. Report "vs numba" as the honest number.
6. **A drop-in postprocess backend alone gives at most 1.03–1.27× end-to-end against numba on single images.** On the 2×2 mosaic the ceiling is 1.23×. The array-native path (ceiling B) raises this to 1.08–2.10× and is the only route to a gain users would clearly notice.

## Caveats

- Shared machine with concurrent load on CPU and GPU0. Numbers are from one machine and are not final (see `.kiro/steering/tech.md`).
- PyTorch eager inference only. A faster engine (TensorRT, ONNX Runtime GPU) would shrink inference and raise the non-inference share further `[unverified]`.
- Mosaics are built from frames of mostly one sequence. Real large aerial images may have different density.
- supervision's `InferenceSlicer` was not measured. It already works on arrays (`Detections`), so its overhead profile differs from SAHI's.
- conf below 0.1 was not measured because SAHI switches GREEDYNMM to NMS there.
- Ceilings assume zero FastPiPo cost. In a SAHI drop-in, building `ObjectPrediction` outputs is not free, so the real gain will be lower.

## Positioning analysis

> **Decision (30 Nov 2026):** approved. The recommended position and all proposed changes below were applied to the plan (§1, §2, §4.3, §4.6, §7.3, §8, §9, §11, §16) and to `.kiro/steering/`.

Plan §8 step 0 says to reposition toward "very dense images / batch jobs with inference on a separate GPU", or stop, if postprocessing is under 5% of total time. Round 2 shows 6–36% on GPU and at most 1.5% on CPU. The options below are judged against the end-to-end ceilings above.

| Option | What FastPiPo ships | Ceiling vs SAHI+numba (GPU) | User code change | Verdict |
| --- | --- | --- | --- | --- |
| Original: faster SAHI postprocess backend | Drop-in greedy NMM returning `ObjectPrediction` | 1.03–1.27× single images, 1.23× 2×2 mosaic (ceiling A) | None | Too small to notice on its own |
| Array-native tiled merging for GPU pipelines | Per-tile model outputs → shift to full-image coordinates → greedy NMM → merged arrays, no Python objects | 1.08–2.10× single images, 1.61–1.69× mosaics (ceiling B) | Call a FastPiPo function instead of `get_sliced_prediction`, or use a SAHI/supervision adapter | Only option with a gain users would notice |
| CPU / edge inference | Any of the above | ≤1.03× | n/a | Drop from the pitch |

### Recommended position

"Array-native merging for tiled detection on GPU: from per-tile model outputs to merged full-image boxes, without Python objects, matching SAHI's greedy NMM exactly."

- **Target users:** dense scenes (≥ ~1,000 raw boxes per image) or large images (aerial, satellite, mosaics) with GPU inference, especially fast inference settings and batch jobs.
- **Why this holds up:** the measured bottleneck is Python-object work (`convert`, `other`, `_apply_merge`, `to_numpy`), not the overlap kernel. That work is hard to speed up in Python, while the kernel already has numba and sparse paths in SAHI.
- **What already fits the plan:** merged array outputs (§4.1 item b) and tile utilities with coordinate shifting (§4.3) are the parts that ceiling B needs. The change is mainly one of emphasis and ordering. Shifting and merging on arrays becomes the core path, and the `ObjectPrediction` adapter becomes a compatibility layer.
- **Trade-off:** the plan's "without users changing how they write their existing code" becomes "one-line change for the full gain". A pure drop-in still exists but gives only ceiling A.

### Proposed changes to the plan (approved and applied 30 Nov 2026)

1. Drop CPU/edge speed from the pitch. Keep aarch64 wheels as a support claim only, as §9 already suggests.
2. Add a level-3 gate criterion next to the existing level-2 one. Proposed: the array-native path is ≥ 1.3× faster end-to-end than SAHI with the numba backend on the densest image and the 2×2 mosaic, using GPU, imgsz 640, batch 8, conf 0.1. The ceilings there are 2.10× and 1.61×.
3. Report every speedup against SAHI with `set_postprocess_backend("numba")`. Show "vs auto" separately with a note that auto picks torchvision on GPU.
4. Spike day 2: measure supervision `InferenceSlicer` the same way, since it is already array-based and its remaining cost is the NMM itself.
5. Consider an upstream SAHI issue or PR about auto backend selection on GPU (torchvision is 1.3–2.0× slower than numba from 200 to 5,000 boxes). It is cheap external evidence for §11, but it narrows FastPiPo's "vs auto" margin.
