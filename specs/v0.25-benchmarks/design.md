# v0.25: benchmarks on Colab, newest references, wider golden tests

Developer, 25 and 26 Dec 2026: published numbers come from a runtime anyone can rent, improvements found on the way go
into this version, and so does the work that was left for later (NumPy 2.6, randomized goldens, supervision 0.36), so
that there is one release.

## Findings

1. **Benchmarks.** The published runs came from a private machine and from older reference versions. Moved to a Google
   Colab T4 (High-RAM) runtime; decision rows of 25 and 26 Dec 2026.
2. **Masks.** `with_nmm` on compact masks was slower than supervision 0.34's own.
3. **3D.** The LUNA16 benchmark sent a whole scan through the detector instead of using the bundle's sliding window.
4. **SAHI 0.18.0** (25 Dec 2026). The merge rule is that of 0.16.0: `greedy_nmm`, `nmm` and `nms` of every backend are
   unchanged. New: the merge classes accept `match_metric` in any case and with surrounding spaces and raise for anything but
   IOU and IOS (0.16.0 computed IoS for every string but `"IOU"`), and a `BoundingBox` rejects inverted, NaN and
   infinite coordinates.
5. **Ultralytics 8.4.259** (26 Dec 2026). The goldens pass unchanged.
6. **NumPy 2.6.** 2.6.0rc1 is the newest; there is no final release, and numba 0.68.1 requires `numpy<2.6`. The package has
   no upper bound, so users are not affected. CI keeps its `<2.6` cap.
7. **supervision 0.36** is announced to remove the public array functions `box_soft_non_max_suppression`,
   `oriented_box_soft_non_max_suppression`, `box_weighted_box_fusion` and others, 27 old import paths
   (`supervision.detection.utils.iou_and_nms`, `.compact_mask`, `.tools.inference_slicer`, ...), and to raise for NaN confidences.
   `fastpipo.supervision` mirrors three of those functions and reads private helpers.
8. **Golden coverage.** Two bugs of 0.23 (the category of merged SAHI rows, native oriented boxes) passed the goldens, because
   their inputs had one category name, no `data` and no `metadata`.
9. **Benchmark gap.** No CPU benchmark timed supervision's box NMS and NMM filters, so nobody noticed that 0.34 made them
   much faster.

## Decisions

- Reference pins: SAHI 0.18.0 and Ultralytics 8.4.259. `golden-legacy` keeps its pins and SAHI 0.15.0.
- The array functions of `fastpipo.supervision` stay when supervision removes its own: they are FastPiPo's public API. They
  call supervision only for input FastPiPo does not take, through its private kernels, never through a deprecated name.
- A test imitates supervision 0.36 on the installed release: what is announced for removal is gone and a use of it
  fails.
- Randomized goldens use fixed seeds, so a failure can be repeated and CI does not depend on luck. A difference is either a
  bug or a rule that `docs/semantics.md` already lists; a test is never loosened.

## Not in this version

- Raising the NumPy cap: when numba supports 2.6 (the weekly `upstream` job `numpy-pre` watches it).
- The Pillow alert (Dependabot #8): no fixed release exists, and only the example notebooks use it.
- Restructuring the long documents, free-threaded wheels, more kernel optimization (declined in v0.23 and v0.24).
