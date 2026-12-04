# v0.5 step 0: probes and timing estimate

Question: can approach A of `.kiro/specs/v0.5-oriented-fusion/design.md` (Python drives the loop, C++ does search, clipping and sums, NumPy runs every transcendental call and `np.dot`) be bit-exact, and is it worth building?

Script: `python benchmarks/python/v0_5_step0.py --out benchmarks/results/v0.5_step0/step0.json`. Machine: Intel Xeon Gold 5218 (x86-64, shared), Linux, Python 3.12. Versions are in the JSON (NumPy 2.5.4, ensemble-boxes 1.0.11, supervision 0.32.3). The five exactness probes also pass on NumPy 1.26.4. aarch64 is checked by CI only (`test-arm`), after the push.

## Exactness probes (all PASS)

| Probe | Result |
| --- | --- |
| `vectorize` | Array `np.radians`/`cos`/`sin`/`hypot` equal the scalar calls. A batched `np.matmul` form of `rotated_box_corners` equals the reference's `local.dot(rot.T)` (0 of 100,000 rows differ); the explicit `lx*cos - ly*sin` form differs on 49,968. Batched `order_quadrangle` equals the per-box function on 100,000 random and degenerate quads; flat list and `(4, 2)` array agree. |
| `sum8` | NumPy sums 8 values as `((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7))`; a left-to-right sum differs on 92,860 of 200,000 rows. |
| `axis0` | `np.add.reduce(pts, axis=0)` on `(4, 2)` adds rows left to right; batched `axis=1` agrees. |
| `floor_mod` | Python `%`, `np.float64 %` and C `fmod` with the sign fix agree on 1,000,000 values. |
| `sv_operands` | supervision's oriented IoU matrix is exactly symmetric; for `i < j` it is v0.3's metric with `i` as subject and `j` as clip (swapped order differs on 350 of 638 pairs). |

## Timing estimate (`timing`, reports only)

The reference function is timed on 3-model synthetic oriented data (`ensemble_rotated_lists`, `ensemble_quad_lists`). The estimate is a **lower bound of the approach-A time**: the NumPy calls that stay in Python (per input box, per join, timed with the reference's own functions on the per-box form, the slowest exact form) plus an assumed 3 µs of Python per box; the C++ steps count as free. So the speedup column is an **upper bound** on the real speedup, not a measurement.

| Function | Boxes per call | Reference (s) | Estimate (s) | Speedup upper bound |
| --- | --- | --- | --- | --- |
| rotated | 1,000 | 0.140 | 0.024 | 5.8× |
| rotated | 3,000 | 0.745 | 0.076 | 9.8× |
| rotated | 10,000 | 6.07 | 0.246 | 24.7× |
| quadrangle | 1,000 | 0.380 | 0.025 | 14.9× |
| quadrangle | 3,000 | 1.73 | 0.076 | 22.8× |
| quadrangle | 10,000 | 12.3 | 0.263 | 46.9× |

Go: every case is far above the 2× line, and the NumPy part per box (11–15 µs) bounds the speed at roughly 70,000 boxes per second. Real numbers come from the Task 7 benchmarks.

Single machine, one data generator, 3 models; not final numbers.
