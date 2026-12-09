# Design: v0.18 — newer reference versions

## Intent

v0.18 is the last version before 1.0. It moves every golden reference to the release 1.0 ships with, so that v0.19
measures the benchmarks once, on the final versions (decision log, 9 Dec 2026, "Roadmap: benchmark suite first").

A trial run on 10 Dec 2026 installed the newest references in a scratch environment and ran the whole suite of
0.17.0 against them: 464 failed, 6,463 passed. Every failure traces to a behavior change in a reference, not a
FastPiPo bug:

| Reference | Pinned | Newest | Change that FastPiPo sees |
| --- | --- | --- | --- |
| SAHI | 0.14.1 | 0.14.2 | NMM merges transitively (PR #1524, `NMMPostprocess._recheck_match = False`); greedy NMM unchanged |
| supervision | 0.32.3 | 0.33.1 | soft-NMS (boxes, oriented boxes, masks) re-selects the highest current score after every decay and decays only pairs with overlap > 0; score dtype rule changed; `_mask_to_rle_counts` removed; `supervision.detection.utils.iou_and_nms`, `supervision.detection.compact_mask` and `supervision.detection.tools.inference_slicer` deprecated (removed in 0.36.0); new `overlap_on=` on `with_nms` / `with_nmm` / `with_soft_nms` and `overlap_metric=` on `with_soft_nms` |
| torch (CPU) | 2.11.0 | 2.15.0 | the AVX2/AVX-512 bilinear kernel computes the source index `s * (j + 0.5) - 0.5` with two roundings instead of one FMA; outputs differ by a few ulp in 4–5% of pixels. 2.12.1, 2.13.0 and 2.14.1 still use the FMA (checked) |
| torchvision | 0.26.0 | 0.29.2 | no failure |
| Ultralytics | 8.4.222 | 8.4.231 | `non_max_suppression(max_det=)` default 300 → 1000 (`PREDICT_MAX_DET`); with `max_det=300` passed to the reference all 71 YOLO decoding goldens pass. New CUDA-only batched NMS for `bs > 1` (float64 boxes, one `torchvision.ops.nms` call) |
| transformers | 5.26.0 | 5.27.0 | no failure |
| ensemble-boxes, mmpose, rtmlib | 1.0.11, 1.3.2, 0.0.16 | same | none |

The supervision soft-NMS rule is unchanged between 0.33.0 and 0.33.1 (`detection/overlap/nms.py` is identical), so
the version boundary is 0.33.0. The build tools (scikit-build-core 1.1.2, nanobind 3.1.0, cmake 4.5.1, ninja 1.13.2),
the lint tools and cibuildwheel 4.3.5 are already the newest releases.

## Decisions (developer, 10 Dec 2026)

- **Policy "ข": support both rules where a reference changed behavior.** The native API takes the new rule as its
  default and keeps the old one behind an explicit option. The drop-ins (`fastpipo.sahi`, `fastpipo.supervision`)
  follow the version the user has installed. CI runs the goldens twice: on the new pins and, in a new job, on the
  old pins.
- **Approach 1** (chosen over: native functions that follow the installed library, rejected because `fpp.*` results
  would then depend on an optional dependency; and loading the old references from wheels in one environment,
  rejected because supervision's soft-NMS cannot be loaded outside its package).
- **Exception for torch bilinear:** FastPiPo follows torch 2.15 only, with no option for the old index rule. No
  drop-in has to match an installed torch, and torch's own result already depends on the CPU (the `DEFAULT`
  capability matches neither rule). The legacy job compares with torch 2.11 within a few ulp.

## Goals

1. New golden pins: SAHI 0.14.2, supervision 0.33.1, torch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.231,
   transformers 5.27.0. ensemble-boxes 1.0.11, mmpose 1.3.2 and rtmlib 0.0.16 stay.
2. Every golden passes on the new pins in `test`, `test-arm`, `test-platform` and `golden-ml`.
3. Every golden passes on the old pins (SAHI 0.14.1, supervision 0.32.3, torch 2.11.0, torchvision 0.26.0,
   Ultralytics 8.4.222, transformers 5.26.0) in the new `golden-legacy` job.
4. Users of supervision 0.33 get no deprecation warning from FastPiPo's own imports.
5. Docs, steering, decision log, CHANGELOG and version 0.18.0 say which versions are matched and how.

## Non-goals

- Any new algorithm or feature beyond what the new references require.
- Reference versions older than the old pins (SAHI < 0.14.1, supervision < 0.32.3): untested, as before.
- Matching torch on CPUs without AVX2, or GPU interpolation.
- Matching Ultralytics' CUDA batched NMS path bit for bit (CI has no GPU); documented as a limit.
- Benchmarks numbers (v0.19). The derived-input keys already include library versions, so they rebuild by themselves.

## Anti-goals

- A native function whose result changes with what is installed.
- A drop-in that silently uses a rule the installed library does not have.
- Weakening a golden criterion to make a version pass (other than the logged torch tolerance in the legacy job).
- Editing old rows of `docs/decisions.md` or old specs.

## Constraints

- `docs/decisions.md` is append-only; every changed default gets a row.
- 0.x allows direct breaking changes without deprecation (v0.10 rule); every changed default is listed under
  "Changed" in the CHANGELOG with the argument that restores the old result.
- torch 2.15 and transformers 5.27 need Python ≥ 3.11; `golden-ml` runs on 3.12. The `test` job's Python 3.10 leg
  installs only `requirements-test.txt` (SAHI 0.14.2 and supervision 0.33.1 support 3.10).
- C++ changes keep the SIMD dispatch rule: the baseline loop, the GCC/clang AVX2 build and the MSVC intrinsic kernel
  (`src/core/bilinear_avx2.hpp`) give the same bits (`tools/bench_simd.py`, `test_masks`).
- supervision stays a lazy, optional import.

## The changes, by reference

### SAHI 0.14.2

- `recheck_match` default becomes `False` (SAHI 0.14.2) on `fpp.nmm`, `merge_tiles(method="nmm")` and
  `fpp.sahi.nmm`. `recheck_match=True` gives SAHI 0.14.1.
- `FastNMMPostprocess` already follows the installed SAHI (`installed_nmm_recheck_match()`); unchanged.
- Goldens compare against the installed SAHI with the rule it has (`NMMPostprocess._recheck_match` when present,
  else `True`). The SAHI + PR #1524 golden (`test_nmm_pr1524_sahi.py`, which patches `has_match` on 0.14.1) keeps its
  role on the old pins; on 0.14.2 the released class is the reference itself.

### supervision 0.33

**soft-NMS rule.** New `semantics` value for the old rule:

- `semantics="supervision"` (and `None`, its default) = supervision ≥ 0.33.0: sort by `np.flip(scores.argsort())`,
  then repeatedly select the remaining detection with the highest current score (first index on ties), decay the
  remaining same-class detections whose overlap with it is > 0 by `exp(-overlap**2 / sigma)`, and skip infinite
  scores, as `_soft_nms_decay_from_iou_matrix` does. Scores come back in the dtype supervision 0.33.1 returns for
  the same inputs: float64 for `class_ids=None` and for integer class ids.
- `semantics="supervision_0_32"` = the current rule (supervision 0.32.3), bits unchanged.
- Applies to every geometry `fpp.soft_nms` takes in supervision semantics (HBB, OBB corners, `masks=`, with
  `keypoints=` carried), to `merge_tiles(method="soft_nms")`, and to `_types.SoftSemantics`.
- `semantics="ensemble_boxes"` is unchanged.

**Drop-in (`fastpipo.supervision`).**

- `with_soft_nms`, `box_soft_non_max_suppression`, `oriented_box_soft_non_max_suppression` and the mask soft-NMS
  path pick `"supervision"` or `"supervision_0_32"` from the installed version (`importlib.metadata`, boundary
  0.33.0), and return the dtype that version returns (also with fractional or float class ids, which supervision
  0.33 promotes with `np.result_type(boxes, scores, categories)`).
- `with_nms`, `with_nmm`, `with_soft_nms` accept the arguments of the installed version's `Detections` methods:
  on ≥ 0.33.0 `overlap_on=` (`None`, `"box"`, `"mask"`, `sv.OverlapOn`) on all three and `overlap_metric=` on
  `with_soft_nms`; on 0.32.3 passing them raises the `TypeError` the reference raises. `overlap_on` follows
  `resolve_overlap_strategy`: `None` = mask, then oriented box, then box; `"box"` ignores masks (carried through);
  `"mask"` without masks raises the reference's `ValueError`. Cases FastPiPo does not compute are delegated to
  supervision, as today.
- `to_compact_mask` stops importing `_mask_to_rle_counts`: FastPiPo encodes the crop RLE itself (supervision's
  column-major counts, starting with a zero run) and constructs `CompactMask(rles, crop_shapes, offsets,
  image_shape)`, which exists in both versions.
- Imports move to names that exist in both versions without a warning: top-level `sv.OverlapMetric`,
  `sv.CompactMask`, and the kernels from wherever each version defines them (`supervision.detection.overlap.nms` on
  ≥ 0.33.0, `supervision.detection.utils.iou_and_nms` on 0.32.3), behind one private helper.
- `sv.OverlapFilter.NONE` is used as the enum member (its `.value` changed to `"keep_all"`); no string compare.
- The array drop-ins (`box_soft_non_max_suppression`, `oriented_box_soft_non_max_suppression`,
  `box_weighted_box_fusion`) stay, with the same results as the installed version's functions, and emit no
  deprecation warning of their own. supervision 0.33 deprecates its public array kernels; where a drop-in delegates
  (empty or infinite input, other mask types) it calls the non-deprecated kernel of that version
  (`_box_soft_non_max_suppression_from_arrays` and its siblings on ≥ 0.33.0, the public function on 0.32.3), so no
  warning reaches the user through FastPiPo. Builder's call (builder check, 10 Dec 2026): the drop-in's contract is
  the result, and the user did not call a deprecated supervision function. supervision ≥ 0.36 (kernels removed) is
  untested, as every unpinned version is.

### torch 2.15

- `bilinear_axis` in `src/core/masks.cpp` computes `src = s * (j + 0.5f)` rounded to float, then `- 0.5f`, with no
  contraction (the compiler must not fuse it; check the flags of `src/core/masks.cpp` and MSVC `/fp`). The row kernels
  are unchanged.
- Affects `resize_masks`, `semantic_masks`, `masks_from_prototypes`, `paste_masks` and the `(output="crop")` windows
  on the bilinear mode. Bicubic heatmaps (`decode_keypoint_rcnn`) and the Preprocessor (cv2) are not affected; their
  goldens pass on 2.15.
- `tests/python/bilinear_reference.py` and the exactness table of `test_bilinear_golden.py` follow the new rule; on
  torch < 2.15 the golden compares within the documented ulp bound instead of bit for bit.

### Ultralytics 8.4.231

- `decode_yolo` and `decode_end2end` default `max_det=1000`; `max_det=300` gives 8.4.222. Other decoders keep their
  own references' defaults (torchvision `detections_per_img`).
- `merge_tiles(semantics="ultralytics")` default `max_det=1000` too: in 8.4.231 `model.predict(tile=...)` passes
  `args.max_det`, which defaults to `PREDICT_MAX_DET = 1000`, into `ops.merge_tiles` (builder check). The test shim's
  `SUPPORTED_VERSION` and the v0.16 claims name 8.4.231 (and 8.4.222 with `max_det=300`).
- Goldens that rely on the default pass `max_det` to both sides, or compare our default with the installed
  Ultralytics default (`ultralytics.utils.PREDICT_MAX_DET` when present, else 300).
- The CUDA batched NMS of 8.4.231 is documented in `docs/semantics.md` as not reproduced (FastPiPo follows the
  per-image CPU loop; results may differ at the threshold on GPU for batches). The benchmarks are not affected: they
  use Ultralytics only to produce boxes and compare FastPiPo with SAHI, supervision or ensemble-boxes on those boxes.

## CI and pins

- `requirements-test.txt`: `sahi==0.14.2`, `supervision==0.33.1`. `requirements-ml.txt`: `torch==2.15.0+cpu`,
  `torchvision==0.29.2+cpu`, `ultralytics==8.4.231`, `transformers==5.27.0`. `requirements-bench.txt` and
  `benchmarks/requirements-quick.txt`: SAHI 0.14.2, supervision 0.33.1, Ultralytics 8.4.231; torch and torchvision stay at 2.11.0 / 0.26.0
  (see "torch for the benchmarks").
- New `requirements-legacy.txt` with the old pins (all six), used only by the new job.
- New CI job `golden-legacy` (Linux x86_64, Python 3.12, NumPy < 2.6, CPU): builds FastPiPo, installs the test
  tools with the legacy pins, downloads the mmpose and rtmlib wheels, and runs `tests/python/golden` and
  `tests/python/reference` with `FASTPIPO_REQUIRE_REFERENCES=all`.
- `upstream.yml`: update the comment that names the pins.
- Goldens read the installed versions through one helper (`tests/python/golden/versions.py`) instead of scattered
  version checks.

## Documentation

- `docs/semantics.md`: a "Reference versions" section (which version each rule is verified on, the options that
  select the old rules, the drop-in version rule); the supervision soft-NMS section describes both rules; the
  torch bilinear and Ultralytics `max_det` notes. Existing `[verified from ...]` tags stay true and gain the new
  versions where re-verified.
- `docs/decisions.md`: rows for policy ข, the three changed defaults, the torch exception, the legacy job, the new
  pins.
- Steering (`product.md`, `tech.md`, `structure.md`) and README: reference versions and the bit-exact claims name
  both versions where both are supported. Old specs are not edited.
- CHANGELOG 0.18.0 (Added, Changed with the restoring argument, Fixed); version 0.18.0 in `pyproject.toml` and
  `CMakeLists.txt`.

## torch for the benchmarks (developer, 10 Dec 2026: option ก)

The benchmarks keep torch 2.11.0 / torchvision 0.26.0 while the goldens move to 2.15.0 / 0.29.2. The measuring machine (Quadro RTX 8000, driver 525.85, CUDA 12.0) cannot run torch 2.15
on GPU: the newest cu126 build is 2.14.1, cu130 needs a newer driver, and torch 2.13.0+cu126 already failed there
(decision log, 2 Dec 2026). The benchmarks compare no FastPiPo result with torch, so torch only runs the models.
Every result file records the versions it ran on; the `requirements-bench.txt` comment states the reason, and a
decision row logs the split.

## Left to the builder

- Exact bit rules of supervision 0.33 soft-NMS per geometry (IoU matrix dtype, score dtype with float categories,
  `-inf` and infinite scores), found by reading supervision 0.33.1 and pinned by goldens.
- Whether the new soft-NMS loop reuses the ensemble-boxes re-selection code in `src/core/soft_nms.cpp` or gets its
  own; only the bits count.
- How golden tests are parametrized over the installed version, and which unit tests need new expectations.
- The task order and commit split.
