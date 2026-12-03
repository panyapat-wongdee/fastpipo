# v0.4 step 0: probing the references before implementing

Question: do the bit-for-bit assumptions of the v0.4 design hold on the installed references? Seven probes in `benchmarks/python/v0_4_step0.py`; the rules they establish are in `docs/semantics.md` ("v0.4 reference rules").

Machine: Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz (AVX-512), Linux-5.4.0-216-generic-x86_64-with-glibc2.31, Python 3.12. Libraries: supervision 0.32.3, ensemble-boxes 1.0.11, numba 0.68.1, pandas 3.1.2. `step0.json` ran on NumPy 2.5.4, `step0_numpy126.json` on NumPy 1.26.4 (throwaway venv with the same pins).

| Probe | What it checks | NumPy 2.5.4 | NumPy 1.26.4 |
| --- | --- | --- | --- |
| `exp` | `np.exp` of a slice equals the same elements of `np.exp` of the whole array (float32 and float64, 1,000,000 values in [-40, 0], lengths 1-4096, offsets 0-63, view and fresh copy) | PASS, 0 of 262,144 slices differ per dtype | PASS |
| `sum_order` | supervision's `np.where(...).sum(axis=0)` equals a sequential row sum (float32 and float64 matrices, 8 to 3,000 boxes) | PASS | PASS |
| `nep50` | `float32_array /= np.float64(c)` | float64 rule: `float32(float64(a) / c)` | **float32 rule**: `float32(a) / float32(c)` |
| `nms_typing` | numba typing of `nms_float_fast`, tested at `thr == ovr` and one ulp below on 100,000 pairs per dtype | PASS | PASS |
| `soft_nms_dtypes` | `cpu_soft_nms_float` against a C-style loop, 8 dtype combinations, 300 trials each | PASS | PASS |
| `ensemble_arithmetic` | `get_weighted_box` of WBF (avg, max), NMW, experimental WBF (avg, max) against C-style scalar loops, plus NumPy's pairwise sum for 1 to 400 elements | PASS | PASS (with the float32 division rule) |
| `supervision_fusion` | `_fuse_single_class_boxes` against a plain float64 loop with `frexp`/`ldexp`, 4,000 problems with ties and all-zero scores | PASS | PASS |

## Findings that change the design

- **`np.exp` position independence holds here**, so plan B (step-wise exp) is not needed on this machine. CI still re-checks it on NumPy 1.26 and aarch64 through the same probe.
- **The NEP 50 rule differs between NumPy 1.26 and 2.x** (445,013 of 1,000,000 values differ). The core takes the rule as a flag measured at import.
- **ensemble-boxes soft-NMS computes IoU in float64 for every float box dtype** (`np.concatenate((boxes, arange))` promotes float16 and float32 to float64). Only the score dtype survives: scores are multiplied in float64 and rounded to their own dtype. Integer boxes clamp to 0 or 1, so every surviving box is `[0, 0, 1, 1]` and the float64 path gives the same numbers. The planned NumPy fallback for non-float32/float64 boxes is therefore unnecessary (the design's "Input outside FastPiPo's dtype policy" is simplified: convert to float64 after `prepare_boxes`, return boxes in the input dtype). float16 with method 3 raises `NotImplementedError` in the reference; the drop-in raises the same.
- **ensemble-boxes NMS (method 3) on float32 boxes** uses float32 areas and float32 coordinate differences widened to float64, a mixed typing the core must reproduce.
- The experimental WBF rescales on float32 table entries, so its result depends on the NumPy scalar promotion rules; the rescale runs in Python with the same expressions.
- Any `method` other than 1, 2, 3 in `nms_method` runs the soft loop with a hard rule (weight 0 where `ovr > Nt`).

Limits: one machine (x86-64 AVX-512). aarch64 and other SIMD back ends are unverified until CI's `test-arm` runs this probe.

Reproduce: `python benchmarks/python/v0_4_step0.py --out benchmarks/results/v0.4_step0/step0.json`.
