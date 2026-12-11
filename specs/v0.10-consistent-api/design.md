# Design: v0.10 — one consistent public API before the freeze

## Intent

After 1.0 the public API can only change with a major version. The pre-1.0 audit of the Python API (6 Dec 2026)
found conventions that differ between functions: two names for the threshold, two meanings of `Groups`, two answers
for "no class ids", a `merge_tiles` signature that does not match the rest, dataclasses that raise on `==`, defaults
that depend on the function instead of the semantics, no typing, and private names that leak from the public modules.
v0.10 settles every convention that cannot be changed later without breaking callers, so that 0.11–0.16 add features
on a stable surface.

Line drawn: a change belongs in v0.10 if making it after 1.0 would break a caller. Anything that can be added later
without breaking anyone (new optional parameters, new methods) waits.

Decision log, 6 Dec 2026: API changes before 1.0 are direct. There are no deprecation aliases, also for `nms`,
`greedy_nmm` and `nmm` published in 0.1.0 and 0.2.0. Nothing is released in v0.10; 0.3.0–0.11.0 are released together
after v0.11.

## Decisions taken in the conversation (7 Dec 2026)

- Scope: every breaking item of the audit that v0.9 did not already fix (listed in Goals). The developer approved all
  of the agent's recommendations in one answer.
- `merge_tiles` stays one function with a stricter signature (approach A below).
- Additive items are deferred (see Non-goals).

## Approaches considered for `merge_tiles`

- **A. One function, stricter (chosen).** Keyword-only tile arguments, `class_ids=None`, one `image_shape`, parameters
  the chosen method does not use raise, and `typing.overload` per `method` so a type checker knows the result type.
  This fixes every finding with the smallest change and does not touch the code that makes the SAHI path bit-exact.
- **B. Split shifting from merging** (`fpp.shift_tiles(...)` and then any merge function). Rejected: SAHI semantics
  match on the shifted boxes rounded to float32 and merge in float64, so the plain merge functions would need two box
  arrays. The API gets more complex and the bit-exact SAHI path is at risk.
- **C. One function per method** (`merge_tiles_nms`, `merge_tiles_wbf`, ...). Rejected: five new public names that
  repeat every tile parameter.

## Goals

Every item applies to the native API (`fpp.*`, `merge_tiles`, `tile_grid`, the v0.7/v0.8 classes and decoders). The
drop-ins (`fastpipo.sahi`, `fastpipo.supervision`, `fastpipo.ensemble_boxes`) keep their reference's names, defaults,
row order, dtypes and error behavior; only their internal calls into the native API change. Section letters are used
by the plan.

### A. Parameter names

1. **One threshold name: `threshold`.** `soft_nms`, `weighted_boxes_fusion` and `non_maximum_weighted` rename
   `iou_threshold` to `threshold` (`metric=` already says IoU or IoS). Error messages say `threshold`. The drop-ins keep
   `iou_thr` / `iou_threshold`.
2. **`soft_nms(method=...)` becomes `decay=`** (`"gaussian"` or `"linear"`). Agent's call: in `merge_tiles`, `method`
   names the algorithm; in `soft_nms` the same word names the decay rule. One word, one meaning.
3. **`greedy_nmm(xyxy=...)` becomes `weight_boxes=`.** The parameter gives the `(N, 4)` boxes whose areas weight the
   merged score for oriented input; `.kiro/steering/tech.md` says parameter names must not assume xyxy. The result
   field `MergeResult.xyxy` keeps its name: it holds axis-aligned xyxy boxes, so the name describes the content.
4. **`merge_tiles`: `full_shape` is merged into `image_shape`** (`(H, W)` of the full image). It is used for the SAHI
   clamp and for masks, and it is taken from a `Tiles` when one is given (passing both still raises).

### B. Results

1. **`Groups` always includes the keeper, first.** For every result with `groups`, row `k`'s members are
   `groups.indices[groups.indptr[k]:groups.indptr[k + 1]]`, and the first member is the input row the output row came
   from: `groups.indices[groups.indptr[:-1]] == keep` for `MergeResult`. Today `MergeResult` lists only the other
   members and `FusionResult` lists all; after v0.10 both list all. For fusion, the first member is the cluster's first
   member, as today.
   `groups.merged[j]` means "member j's box is part of the output box": the keeper is `True`; NMS-suppressed members
   are `False`; greedy NMM / NMM members are `True` where phase 2 merged them, as today; fusion members are all `True`.
   The `Groups` docstring states this rule; each result docstring links to it. The order of the other members is
   unchanged (rank order for NMS and greedy NMM, claim order for NMM).
2. **`class_ids` is `None` in every result when the input had no class ids.** `MergeResult.class_ids` returns `None`
   instead of an int64 zero array, as `FusionResult` already does.
3. **Row order has one rule per result class, written on the class.**
   - `MergeResult` rows (and `keep`) follow today's orders, which are now written down as the rules. Agent's call
     (builder check): the rules document the orders the references give, so no keeper changes on tied scores.
     - `greedy_nmm` and `nmm`: with class ids and `class_agnostic=False`, one bucket per class in ascending class id;
       within a bucket, the tie-break order of `docs/semantics.md` ("Ordering (all modes)": descending score, then
       x1, y1, x2, y2, then input index).
     - `nms`: SAHI's `batched_nms` order, descending score over all classes, equal scores by ascending class id and
       then the tie-break order (class-agnostic: the tie-break order). Corrected while writing the plan: SAHI's NMS
       re-sorts keepers across classes, so it does not follow the bucket rule of greedy NMM.
     The only case that follows neither rule today is `nms` with supervision semantics (axis-aligned, oriented and
     `masks=`), which returns ascending input order and moves to the `nms` rule.
     `merge_tiles(method="nms", semantics="supervision")` follows.
   - `SoftNmsResult.keep` is in ascending input order, matching `scores`, which are in input order. This is already
     true for supervision semantics; `semantics="ensemble_boxes"` moves from the reference loop's layout to input order.
   - `FusionResult` rows are in descending fused score, as both references sort them (already true; documented only).
   - The drop-ins keep the reference's order. `fastpipo.supervision.with_nms` and the ensemble-boxes `soft_nms`
     drop-in must reorder on their side if they used the native order.
4. **Every public dataclass that holds arrays uses `eq=False`**: `Groups`, `MergeResult`, `SoftNmsResult`,
   `FusionResult`, `MultiLabel`, `ClassifyResult`, `CropMasks`, and any other public dataclass with an ndarray field
   (the builder lists them). `==` falls back to identity and `hash` works. `frozen=True` stays. `Tiles` is the
   exception and keeps its value-based `__eq__` / `__hash__` (agent's call: a tile layout is a value that callers
   compare, and it already hashes).
5. **`ClassifyResult._order` is hidden**: not a constructor argument, not in `repr`, not in `dataclasses.fields()` as a
   public field. `above()` keeps working.
6. **`GreedyNmmResult` is removed.**
7. **`nms` returns a `MergeResult`, like every other merge function; `nms_result` is removed.** Agent's call. This
   reverses the decision row of 30 Nov 2026 ("`fpp.nms` returns kept indices"): with one return type per family,
   `fpp.nms(...).keep` gives the indices. `fastpipo.sahi.nms` (drop-in) still returns what SAHI returns.
8. **Fusion output dtype: non-float input is converted first, reference dtypes stay.** Agent's call (builder check):
   the ensemble-boxes golden tests compare dtypes bit for bit, so the reference's output dtypes are kept and logged as
   the documented exception to the dtype policy:
   - `semantics="ensemble_boxes"` (2D, 1D, 3D) and `non_maximum_weighted` return what ensemble-boxes 1.0.11 returns
     (float64 for WBF, float32 for NMW), whatever the input dtype. No change.
   - `semantics="supervision"` (2D): integer and float16 boxes are converted to float32 before the output dtype is
     computed, so int32 boxes no longer give float64. Float32 and float64 input keep today's rule
     (`result_type(boxes, scores, float32)`, as supervision computes it).
   The exception goes in the decision log, `docs/semantics.md` and the `weighted_boxes_fusion` docstring.

### C. Defaults

1. **`metric=None` is resolved from the function and the semantics:** `nms`, `soft_nms`, `weighted_boxes_fusion` →
   `"iou"`; `greedy_nmm` and `nmm` → `"ios"` for sahi semantics and `"iou"` for supervision semantics (oriented boxes and
   `masks=` use supervision semantics, so they get `"iou"`, as supervision does); `merge_tiles` follows its method.
   Today `greedy_nmm(semantics="supervision")` defaults to IoS while supervision defaults to IoU.
2. **`semantics=None` everywhere.** `soft_nms` changes its default from the literal `"supervision"` to `None`
   (resolving to supervision). One table in `docs/semantics.md` lists what `None` resolves to for each function and
   input shape, and each docstring has its row.

### D. `merge_tiles`

New signature (names of the method parameters as in A):

```python
merge_tiles(boxes, scores, class_ids=None, *, tile_counts, tiles, method="greedy_nmm", image_shape=None,
            threshold=None, metric=None, class_agnostic=False, semantics=None, recheck_match=None, sigma=None,
            num_models=None, masks=None)
```

1. `tile_counts` and `tiles` are keyword-only and required. `tiles` is a `Tiles` or a `(T, 2)` integer offset array
   (today's `tile_offsets`). Agent's call on the name: `Tiles` is the recommended input.
2. `class_ids` is optional, as everywhere else.
3. A method parameter that the chosen method does not use raises `TypeError` when it is passed (not `None`):
   `recheck_match` (nmm only), `sigma` (soft_nms only), `num_models` (wbf only), `threshold` (not soft_nms). The
   defaults (`threshold=0.5`, `recheck_match=True`, `sigma=0.5`) are applied after this check.
4. An unknown `method` raises `ValueError` listing all five: `greedy_nmm`, `nmm`, `nms`, `soft_nms`, `wbf`.
5. `typing.overload` per `method` literal: `MergeResult` for `greedy_nmm`, `nmm`, `nms`; `SoftNmsResult` for
   `soft_nms`; `FusionResult` for `wbf`.
6. `soft_nms` itself gets the same rule for `threshold`: it is used only by `semantics="ensemble_boxes"` with
   `decay="linear"`, so passing it otherwise raises `TypeError`; the default is `None`, meaning 0.5 where used.

### E. `tile_grid` pair order

`image_shape` stays `(height, width)`. A pair passed as `tile_size`, `overlap_ratio` or `overlap_px` needs an explicit
`order="hw"` or `order="wh"` (keyword); a pair without `order` raises `TypeError` with a message that names both
choices. Scalars need no `order`. `order` with only scalars is allowed and ignored.

Agent's call, a change from the example names given in the conversation (`tile_hw=` / `tile_wh=`): pair variants of
each parameter would mean four or more new parameters, and an overlap pair would mix ratio and pixel units by
semantics. One `order` keyword removes the silent transposition (a supervision user's `(w, h)` read as `(h, w)`)
without new parameters.

### F. Validation and errors

1. **Thresholds are checked to be in `[0, 1]` in every native function**: `nms`, `greedy_nmm`, `nmm` (both
   semantics), `soft_nms`, `non_maximum_weighted`, `merge_tiles` (WBF already does). The SAHI drop-in keeps accepting any
   finite value, as SAHI does.
2. **One rule for the exception type**: a wrong Python type is `TypeError`; a right type with a wrong value, shape or
   option name is `ValueError`. So `threshold=None`, `threshold="0.5"` and `threshold=True` are `TypeError` (real numbers
   only: `int`, `float`, NumPy real scalars, not `bool`); `metric=3` is `TypeError`, `metric="giou"` is `ValueError`.
   Applied to numeric parameters (`threshold`, `sigma`, `score_threshold`, `top_k`, `num_models`, ...) and option
   strings (`metric`, `semantics`, `method`, `decay`, `conf_type`, `clustering`, `chain`, `output`, `order`,
   `activation`, `layout`) of the native API. Array dtype checks from v0.9 keep their current types.
3. **Mask decoders: one batch rule, stated in each docstring.** An `ImageMeta` (or a one-image `BatchMeta`) gives one
   result; a `BatchMeta` of more images gives a list, one entry per image. `semantic_masks` already does this;
   `resize_masks` and `masks_from_prototypes` keep rejecting multi-image metas with a message that says to call per
   image (batch support can be added later without breaking callers). `paste_masks` accepts `image_shape` as any
   length-2 sequence of integers, NumPy arrays included, or an `ImageMeta` (its original image shape).
4. **Large integer coordinates**: no code change. The dtype-policy docs and the docstrings say that integer boxes are
   converted to float32, so coordinates above 2²⁴ lose precision, and that callers who need them pass float64.

### G. Namespace and typing

1. `__all__` in `fastpipo.sahi` and `fastpipo.supervision`. Helpers imported into public modules get a leading
   underscore (`sv_decayed`, `sv_decayed_obb`, `fuse_rows`, `eb_soft_arrays`, and `MergeResult` in `fastpipo.sahi`).
   `fastpipo.ensemble_boxes` keeps its `__all__`. The top-level `__all__` drops removed names.
2. `py.typed` ships in the wheel and the sdist.
3. Annotations on every public function, method and class in `fastpipo`, `fastpipo.sahi`, `fastpipo.supervision`
   and `fastpipo.ensemble_boxes`: `numpy.typing.ArrayLike` for inputs, `np.ndarray` for outputs, `Literal[...]` for
   option strings, and the overloads in D5. Annotations must not import SAHI or supervision at runtime (use
   `TYPE_CHECKING`).
4. `_core.pyi` for the nanobind module, generated by nanobind's stub generator at build time and installed with the
   module.
5. Checks: a test that `typing.get_type_hints` resolves for every name in every `__all__`. Adapter annotations name
   reference types as strings (`"sv.Detections"`, SAHI's `ObjectPrediction`); the test passes the imported reference
   modules as `localns` and is subject to `FASTPIPO_REQUIRE_REFERENCES` like any other reference test; `check_dist.py` (and the CI
   `package` job) fails if `py.typed` or `_core.pyi` is missing from the wheel. Running a type checker in CI is v0.11
   (lint).
6. Docstrings for the fields of the result classes touched in B (today they are comments, which `help()` does not
   show).

### H. Documents, tests, version

1. Tests and benchmarks move to the new names and conventions. Golden tests compare the same values as before; where
   a test relied on a changed convention (keeper not in `groups`, zero `class_ids`, input-order `nms` with supervision
   semantics), it adapts its comparison, never its tolerance.
2. New tests for each rule: keeper first in `Groups` for every method; `class_ids is None`; `==`/`hash` on results;
   row order per result class; `merge_tiles` unused-parameter errors and the five-method message; `tile_grid` pairs
   without `order`; threshold range in every native function; `TypeError` vs `ValueError`; `paste_masks` image shapes;
   fusion output dtypes; namespace contents; typing hints.
3. `CHANGELOG.md` `## 0.10.0 - unreleased` with a migration table (old call → new call) for every breaking change.
4. README, `docs/semantics.md` (defaults table, row-order rules, `Groups` rule), `docs/architecture.md` and
   `.kiro/steering/tech.md` (parameter names, `metric`/`semantics` defaults, exception rule) updated.
5. Decision rows for: one threshold name, `decay`, `weight_boxes`, `Groups` with the keeper, `class_ids` None, row
   order, `eq=False`, `nms` returns `MergeResult` (reverses 30 Nov 2026), fusion dtype, metric/semantics defaults,
   `merge_tiles` signature, `tile_grid` `order`, threshold range, exception rule, mask batch rule, typing.
6. Version `0.10.0` in `pyproject.toml` and `python/fastpipo/__init__.py`.

## Non-goals

- Additive features: `out=` on decoders, `image_index=` for batched NMS, `CropMasks.__getitem__`, dtype-likes in
  `Preprocessor(dtype=...)`, `BatchMeta` support in `resize_masks` / `masks_from_prototypes`, an `order=` option on
  results.
- Converting int64 coordinates to float64 (documented instead, F4).
- Matching supervision's error message texts in `with_nms` / `with_nmm`.
- Docstrings beyond the result classes in B (v0.15 documentation).
- A type checker in CI, clang-format, clang-tidy (v0.11).
- Raw detector output decoding and `max_det` (v0.13).
- Any change to the drop-ins' public behavior, reference pins (v0.16), or the C++ public headers' API beyond what B1
  needs.
- Tagging, pushing or releasing.

## Anti-goals

- Deprecation aliases or compatibility shims for old names (decided: changes are direct).
- A changed golden value. The set of output rows and every box, score and class id stay bit-identical; only the
  conventions in B1–B3 and B8 change how results are laid out or typed (B8 only for integer and float16 input). If a change alters a value, stop and report.
- A slower kernel or full postprocess. Adding the keeper to `Groups` must not show up in the level-1 and level-2
  timings beyond noise.
- A drop-in that behaves differently from its reference after the internal renames.

## Constraints

- Runtime dependency stays `numpy>=1.26`; `typing_extensions` is not added (Python 3.10 has `Literal` and `overload`).
  No Python or nanobind headers in `include/` or `src/core/`. `-ffp-contract=off` stays.
- English only in the repository. No weights, datasets, home paths, `secret/` or `semantic-review/` content committed.
- The developer pushes; CI results are seen only after a push. Local verification (full pytest, C++ normal and ASan,
  the CPU-only ML venv, a NumPy 1.26 run of the touched files, `check_dist.py` on a built wheel) must pass before the
  work is reported done.

## Left to the builder

- Where the keeper is added to `Groups` (C++ output stage or the Python result builder), as long as the timing
  anti-goal holds.
- How unused `merge_tiles` parameters are detected (sentinel or `None` defaults) and the exact error wording (it names
  the parameter and the method).
- Validator helper names and where they live (`_api.py` or a new private module).
- How `_core.pyi` is generated (`nanobind_add_stub` in CMake or a build step) as long as it ships in the wheel.
- The full list of public dataclasses with array fields for B4.
- Task order, as long as each task carries its tests and the suite is green after each task.
