# v0.6 step 0: probes of the 3D and 1D WBF references

Question: which exact rules must the 3D and 1D weighted box fusion of FastPiPo v0.6 follow to match ensemble-boxes 1.0.11 bit for bit?

Script: `python benchmarks/python/v0_6_step0.py --out benchmarks/results/v0.6_step0/step0.json`. Machine: x86-64 Linux, Python 3.12. Versions are in the JSON (NumPy 2.5.4, ensemble-boxes 1.0.11, numba 0.68.1). All six probes also pass on NumPy 1.26.4. aarch64 is checked by CI only (`test-arm`), after the push.

| Probe | Result |
| --- | --- |
| `numba_types` | The numba IoU kernel types `boxAVol` as float32 when the cluster row `A` is float32 (a joined cluster) and as float64 otherwise; `boxBVol`, `interVol`, `xA`..`zB` and `iou` are float64. A NumPy-array oracle with those types equals numba on 200,000 pairs (random, identical, touching, within 1e-7 of IoU 0.55) for both signatures (0 mismatches). Using a float64 volume for `A` would change 46,427 of them. |
| `numba_nan` | numba's `max(a, b)` is `b if b > a else a`, `min(a, b)` is `b if b < a else a`, `max(0, NaN)` is 0. A NaN or inf in `A` (the cluster row) gives `interVol` 0 and IoU 0.0; a NaN in `B` (the new box) gives NaN. A scalar Python oracle matches numba on every case. |
| `iou_1d` | `bb_iou_array` equals `inter / ((la + lb) - inter)` in float64 on 50,000 segments (identical, touching, zero length); a label mismatch sets the IoU to -1, which still takes part in `argmax`. |
| `rescale_3d` | The pre-rescale score is the float32 row element of a joined cluster or the float64 element of a singleton; `score * min(ws, n) / ws` (or `score * n / ws`) in NumPy scalar arithmetic reproduces the reference for float64, float32, float16 and int64 weights (0 of 300 trials differ per case). `float(score) * weights[t]` takes the weights' dtype under NEP 50, so the row score is already rounded to it. |
| `dtype_3d` | Output dtype float32 for boxes, scores and labels when every cluster of every label is joined; float64 as soon as one singleton exists; empty input gives float64 `(0, 6)`. |
| `division_warnings` | Zero total score: `get_weighted_box` warns "invalid value encountered in divide" (array division, once per call); the rescale with `weights.sum() == 0` warns "invalid value encountered in scalar divide" (once per cluster). All `RuntimeWarning`. |

Single machine; the rules, not timings, are the result. They are written up in `docs/semantics.md`, "v0.6 reference rules".
