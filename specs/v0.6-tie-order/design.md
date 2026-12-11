# Design: reference tie order for the remaining ensemble-boxes drop-ins (part of 0.6.0)

## Intent

In v0.6 the drop-in `weighted_boxes_fusion_1d`, `_3d` and the HBB `weighted_boxes_fusion` of `fastpipo.ensemble_boxes`
started ordering equal scores with the reference's own `argsort` calls, so they match ensemble-boxes 1.0.11 bit for bit
with tied scores too. The developer decided (5 Dec 2026) to do the same for the other drop-in functions that sort:
`non_maximum_weighted`, `weighted_boxes_fusion_experimental`, `weighted_boxes_fusion_rotated`,
`weighted_boxes_fusion_quadrangle`, and `nms` / `nms_method(method=3)`. Real model scores tie often (fp16 or quantized
outputs; every scan and video of the v0.6 level-3 benchmark had ties), so "bit for bit when scores are distinct" is
not enough for a drop-in.

The work ships in 0.6.0 (0.3.0 to 0.6.0 are still unreleased).

## Not in scope

- The native API (`fpp.weighted_boxes_fusion`, `fpp.non_maximum_weighted`, `fpp.soft_nms`, `fpp.nms`): it keeps
  FastPiPo's tie rule (decision of 5 Dec 2026, "The native call keeps FastPiPo's tie rule").
- `soft_nms` / `nms_method(method=1|2)`: the reference loop selects with `argmax` (first index), which FastPiPo already
  follows; there is no sort to reproduce. The earlier statement that soft-NMS uses FastPiPo's tie rule was wrong and
  is corrected in the docs.
- The supervision adapters (supervision's own unstable `argsort` is a separate question).

## Reference behavior (read from the installed ensemble-boxes 1.0.11)

| Function | Visit order | Final order |
| --- | --- | --- |
| NMW (`ensemble_boxes_nmw.py`) | per label in first-seen order, `current_boxes[:, 1].argsort()[::-1]` on a float64 table of 6 columns (`[label, score*w, x1, y1, x2, y2]`) | `overall_boxes[:, 1].argsort()[::-1]` on the concatenated float32 rows (6 columns) |
| experimental WBF (`ensemble_boxes_wbf_experimental.py`) | one global `data[:, 1].argsort()[::-1]` on the prefiltered `data` (8 columns, its own dtype) before the split by `np.unique(labels)` | `overall_boxes[:, 1].argsort()[::-1]` on float32 rows (8 columns) |
| rotated (`ensemble_boxes_wbf_rotated.py`) | per label, `argsort()[::-1]` on a float64 table of 9 columns | float64 table of 9 columns |
| quadrangle (`ensemble_boxes_wbf_quadrangle.py`) | per label, `argsort()[::-1]` on a float64 table of 12 columns | float64 table of 12 columns |
| NMS (`nms_float_fast`, numba) | per label in `np.unique` order, `scores.argsort()[::-1]` **inside numba** on `scores_by_label` (its own dtype) | the kept indices in selection order, labels concatenated |

NumPy's `argsort` copies a strided column to a contiguous buffer, so only the values, their dtype and their count
decide the order. numba compiles `argsort` to its own quicksort, which differs from NumPy's; reproducing NMS needs
numba's.

## Design

- Python computes the visit and final orders with the same calls on arrays of the reference's dtype
  (`_reference_visit_order`, `_reference_final_order` in `python/fastpipo/_fusion.py`, already used by WBF), and hands
  the visit order to the existing C++ cores, which already take an order (`eb_fuse`, the oriented fusion state) or get
  one (`eb_nms`).
- NMS: `eb_nms` gains an optional order. The drop-in computes it per label with an `argsort` compiled by numba,
  imported lazily (numba is a dependency of ensemble-boxes, not of FastPiPo). Without numba it keeps FastPiPo's tie
  rule and logs one debug message. The first call compiles the function (a one-time cost, as in the reference).
- Exactness holds on the machine and the NumPy and numba versions in use, as for WBF: the reference's tie order itself
  depends on them.

## Tests

Golden tests with tied scores (rounded to 1 and 2 decimals) compare strictly (no tie fallback) for each function and
its `conf_type` values, plus the cases in the plan's Review Focus. Existing tests stay unchanged.

## Benchmarks

`bench_v0_4.py` and `bench_v0_5.py` are re-run in full on the final code; the tables and the ranges quoted in the
READMEs, `README.md` and `.kiro/steering/product.md` are updated where they move.
