# v0.18 Reference Versions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move every golden reference to its newest release (SAHI 0.14.2, supervision 0.33.1, torch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.231, transformers 5.27.0), with the new rule as the native default, the old rule behind an explicit option, drop-ins that follow the installed version, and a `golden-legacy` CI job on the old pins, as version 0.18.0 (unreleased).

**Architecture:** One task per reference whose behavior changed, then pins and CI, then docs. Goldens read installed versions from one helper and assert the rule that version has, so the same test files pass in the new environment and in the legacy one. The new supervision soft-NMS is a C++ re-selection loop over the existing overlap pair lists, with every `exp` still computed in NumPy.

**Tech Stack:** C++17, nanobind, NumPy 1.26 and 2.x, pytest, hypothesis, GitHub Actions.

**Spec:** `.kiro/specs/v0.18-reference-versions/design.md` (section names below refer to it).

## Global Constraints

- New pins: `sahi==0.14.2`, `supervision==0.33.1`, `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`, `ultralytics==8.4.231`, `transformers==5.27.0`. Old (legacy) pins: `sahi==0.14.1`, `supervision==0.32.3`, `torch==2.11.0+cpu`, `torchvision==0.26.0+cpu`, `ultralytics==8.4.222`, `transformers==5.26.0`. Unchanged: ensemble-boxes 1.0.11, mmpose 1.3.2, rtmlib 0.0.16, build and lint tools.
- Benchmarks keep `torch==2.11.0` / `torchvision==0.26.0` (design "torch for the benchmarks").
- A native function never reads the installed reference version. Only `fastpipo.sahi` (already) and `fastpipo.supervision` do.
- No golden criterion is weakened, except the torch < 2.15 bilinear tolerance (design "torch 2.15").
- Old bits stay reachable: `recheck_match=True`, `semantics="supervision_0_32"`, `max_det=300`. Each existing test that pinned an old default now passes the old option explicitly and keeps its expected values.
- Every `exp` of a soft-NMS rule is computed in NumPy (as today); C++ only selects and multiplies.
- `docs/decisions.md` append-only. Never push, tag or release. English only. No `secret/`, home paths, weights, datasets or `semantic-review/` in commits. Commit with `GIT_AUTHOR_NAME="Panyapat Wongdee" GIT_AUTHOR_EMAIL="panyapat_wongdee@hotmail.com"` and the same `GIT_COMMITTER_*` (no global git config on this machine).
- Environments: new pins `/tmp/upvenv` (Python 3.12, CPU torch 2.15; reinstall FastPiPo with `PIP_CONSTRAINT=requirements-build.txt /tmp/upvenv/bin/pip install --no-build-isolation -q .`); legacy pins `/tmp/mlvenv` (`/tmp/ml_tests.sh <pytest args>` reinstalls and runs); build env `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`; NumPy 1.26 `/tmp/v126` (`/tmp/sync126.sh`, rebuild `_core` with `/tmp/v126/bin/pip install --no-deps --no-build-isolation -q .` after C++ changes). Run goldens with `FASTPIPO_REQUIRE_REFERENCES=all HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 FASTPIPO_MMPOSE_WHEEL=/tmp/mmpose_dl/mmpose-1.3.2-py2.py3-none-any.whl FASTPIPO_RTMLIB_WHEEL=/tmp/rtmlib_dl/rtmlib-0.0.16-py3-none-any.whl`.
- "Both envs pass" in a step means: the named tests pass in `/tmp/upvenv` and in `/tmp/mlvenv`.
- `python -m mypy` clean; `tests/python/test_typing.py` passes; clang-format and clang-tidy clean on changed C++.

## Review Focus

- Two detections whose current scores become equal after decay (initial scores distinct): the new rule selects the one with the lower sorted position, as `np.argmax` does (Task 4: `test_reselect_tie_after_decay`).
- Infinite confidence under the new rule: the native API rejects it (`ValueError`, as for every native function); the drop-in passes it to supervision 0.33 and returns its result, with no deprecation warning (Task 5: `test_with_soft_nms_inf_delegates_without_warning`).
- A pre-release or local version string (`0.33.0rc1`, `0.33.1+local`, `0.32.3.post1`): the drop-in reads the leading release numbers and picks the rule of that release (Task 5: `test_sv_rule_parses_version_strings`).
- `overlap_on="mask"` on detections without masks, and `overlap_on=` on supervision 0.32.3: the reference's `ValueError` and the `TypeError` of an unknown keyword (Task 5: `test_overlap_on_errors_follow_installed`).
- One detection, an empty input, and `score_threshold` equal to a decayed score under the new rule: one score unchanged; empty float64 result; equal is dropped (`>` keeps) (Task 4: `test_reselect_small_inputs`).

---

### Task 1: Version helper for the goldens, SAHI 0.14.2 default

**Files:**
- Create: `tests/python/golden/versions.py`, `tests/python/test_golden_versions.py`
- Modify: `python/fastpipo/_api.py` (`nmm`, `_merge_impl` defaults), `python/fastpipo/_tiles.py` (`merge_tiles` nmm default and overloads), `python/fastpipo/sahi.py` (`nmm` default, docstrings), `tests/python/golden/test_nmm_sahi.py`, `test_merge_tiles_methods.py`, `test_nmm_pr1524_sahi.py`, `test_adapter_sahi_masks.py`, and unit tests that relied on `recheck_match=True` by default (`git grep -n "nmm(" tests/python/*.py`)

**Interfaces:**
- Produces (`tests/python/golden/versions.py`, imports each library lazily, every value computed once):
  - `release(dist: str) -> tuple[int, ...] | None`: leading integers of `importlib.metadata.version(dist)` (`"0.33.0rc1"` → `(0, 33, 0)`), `None` when not installed.
  - `sahi_recheck_match() -> bool`: `NMMPostprocess._recheck_match` if present, else `True`.
  - `sv_soft_semantics() -> str`: `"supervision"` for supervision ≥ 0.33.0, else `"supervision_0_32"`.
  - `torch_bilinear_exact() -> bool`: torch ≥ 2.15.0.
  - `ultralytics_max_det() -> int`: `ultralytics.utils.PREDICT_MAX_DET` if present, else 300.
- Produces: `recheck_match` default `False` on `fpp.nmm`, `merge_tiles(method="nmm")`, `fpp.sahi.nmm`.

- [ ] **Step 1: Failing tests.** `test_golden_versions.py`: `test_release_parses` (monkeypatch `importlib.metadata.version` to return `"0.33.0rc1"`, `"0.33.1+local"`, `"0.32.3.post1"`: `(0, 33, 0)`, `(0, 33, 1)`, `(0, 32, 3)`; a missing distribution gives `None`). In `test_nmm_sahi.py` and `test_merge_tiles_methods.py`, call FastPiPo with its default and compare with the installed SAHI; add `test_default_recheck_match_is_sahi_0_14_2` (`inspect.signature(fpp.nmm).parameters["recheck_match"].default is False`, same for `fpp.sahi.nmm`). `test_nmm_pr1524_sahi.py`: the patched-`has_match` reference runs only when `sahi_recheck_match()` is `True`; on 0.14.2 `test_postprocess_class_follows_installed_sahi` expects the released class's transitive result (`[[0, 0, 20, 10]]` in `test_pr_example`).
- [ ] **Step 2:** Run in `/tmp/upvenv`: the default test fails.
- [ ] **Step 3:** Change the three defaults; docstrings name SAHI 0.14.2 for `False` and 0.14.1 for `True`. Unit tests that expected the 0.14.1 result now pass `recheck_match=True`.
- [ ] **Step 4:** Both envs pass: `tests/python/golden/test_nmm_sahi.py test_nmm_pr1524_sahi.py test_merge_tiles_methods.py test_adapter_sahi_masks.py tests/python/test_golden_versions.py` and `tests/python -k nmm`.
- [ ] **Step 5:** Commit `feat: nmm follows SAHI 0.14.2 by default (recheck_match=False); goldens follow the installed SAHI`.

### Task 2: Ultralytics 8.4.231 `max_det` default

**Files:**
- Modify: `python/fastpipo/_decode_detect.py` (`decode_yolo`, `decode_end2end`), `python/fastpipo/_tiles.py` (ultralytics semantics `max_det` default and docstring), `python/fastpipo/_ultra_tiles.py` if it holds the default, `benchmarks/harness/ultralytics_shim.py`, `tests/python/golden/test_decode_yolo_golden.py`, `test_merge_tiles_ultralytics_golden.py`, `test_tile_grid_ultralytics_golden.py`, `test_ultralytics_payloads_golden.py`; unit tests in `tests/python/test_decode_yolo.py` that rely on 300

**Interfaces:**
- Consumes: `versions.ultralytics_max_det()`.
- Produces: `max_det=1000` default on `decode_yolo`, `decode_end2end`, `merge_tiles(semantics="ultralytics")`; `ultralytics_shim.SUPPORTED_VERSIONS = ("8.4.222", "8.4.231")` (replaces `SUPPORTED_VERSION`; the warning names both).

- [ ] **Step 1: Failing tests.** `test_decode_yolo_golden.py::reference` passes `max_det=versions.ultralytics_max_det()` unless the case sets one, and the case calls FastPiPo with `max_det=` the same value only when the installed default is not FastPiPo's; add `test_default_max_det_is_ultralytics_8_4_231` (signature defaults of `decode_yolo`, `decode_end2end` and `fpp.merge_tiles`' ultralytics overload are 1000). Shim test: `register()` logs no warning on either supported version.
- [ ] **Step 2:** Run in `/tmp/upvenv`: the default test fails; the 10 + 4 YOLO goldens of the trial run pass with the explicit reference value.
- [ ] **Step 3:** Change the defaults; docstrings: "1000 (Ultralytics 8.4.231 `PREDICT_MAX_DET`); 300 gives 8.4.222". Old-default unit tests pass `max_det=300`.
- [ ] **Step 4:** Both envs pass `tests/python/golden -k "yolo or ultralytics or end2end"` and `tests/python/test_decode_yolo.py`.
- [ ] **Step 5:** Commit `feat: Ultralytics decoders and tile merge default to max_det=1000 (8.4.231)`.

### Task 3: torch 2.15 bilinear source index

**Files:**
- Modify: `src/core/masks.cpp` (`bilinear_axis`), `CMakeLists.txt` (only if needed to forbid contraction of that expression), `tests/python/bilinear_reference.py`, `tests/python/golden/test_bilinear_golden.py`, `tests/cpp/test_masks.cpp` (expected values that encode the FMA index, if any), golden tests of `resize_masks` / `masks_from_prototypes` / `paste_masks` that compare with torch

**Interfaces:**
- Produces: `bilinear_axis` computes `const float t = s * (static_cast<float>(j) + 0.5f); float src = t - 0.5f;` with `t` rounded to float (no FMA). Row kernels unchanged.

- [ ] **Step 1: Failing test.** `test_bilinear_golden.py`: `_exact()` is applied only when `versions.torch_bilinear_exact()`; otherwise every size uses the ulp bound. The existing `SIZES` table stays. Add `test_index_rule_matches_torch_2_15` in `tests/python/test_pack_kernel.py` or a new `tests/python/test_bilinear_index.py` (no torch): `_core.bilinear_f32` on `rng(5).normal((28, 28))` to `(137, 137)` equals `bilinear_reference` bit for bit, and `bilinear_reference` uses the two-rounding index.
- [ ] **Step 2:** Run in `/tmp/upvenv`: 4 bilinear goldens fail (trial run), the new reference test fails.
- [ ] **Step 3:** Change the index. Add `-ffp-contract=off` for `src/core/masks.cpp` on GCC and clang in `CMakeLists.txt` (`set_source_files_properties`), so the multiply and the subtraction are never fused; the explicit `std::fma` calls of the row kernels are unaffected. MSVC's default `/fp:precise` does not contract; leave it. `tools/bench_simd.py` reports equal bits for the baseline and AVX2 loops.
- [ ] **Step 4:** `/tmp/upvenv`: `tests/python/golden/test_bilinear_golden.py` and every mask golden bit for bit; `/tmp/mlvenv`: the same within the ulp bound; C++ tests (`ctest` in a `-DFASTPIPO_BUILD_TESTS=ON` build) pass.
- [ ] **Step 5:** Commit `fix: bilinear source index follows torch 2.15 (no FMA); torch < 2.15 compared within the ulp bound`.

### Task 4: Native supervision 0.33 soft-NMS rule

**Files:**
- Modify: `include/fastpipo/algorithms/soft_nms.hpp`, `src/core/soft_nms.cpp`, `src/bindings/module.cpp`, `python/fastpipo/_types.py` (`SoftSemantics`), `python/fastpipo/_soft_nms.py`, `python/fastpipo/_mask_merge.py` (`resolve_semantics`, `run_soft_nms`), `python/fastpipo/_tiles.py` (soft_nms semantics), `python/fastpipo/_core.pyi` is generated; `tests/cpp/test_soft_nms.cpp`, `tests/python/test_soft_nms_cases.py`, `tests/python/golden/test_soft_nms_golden.py`, `test_soft_nms_obb_golden.py`, `test_mask_merge_golden.py`, `test_merge_tiles_methods.py` (soft_nms slicer cases), `test_adapter_supervision_obb_soft.py::test_merge_tiles_soft_nms_obb_matches_slicer`; unit tests that pin 0.32.3 scores (`git grep -n "soft_nms" tests/python/*.py`)

**Interfaces:**
- Produces (C++, `namespace fastpipo`): `template <class S> std::vector<S> sv_reselect(const S* scores, const std::int64_t* rank, std::size_t n, const std::int64_t* i, const std::int64_t* j, const double* factor, std::size_t m);` — `rank[k]` is the sorted position of row k; pair `(i[p], j[p])` with multiplier `factor[p]` is undirected (both rows decay each other when selected first). Loop: select the remaining row with the highest current score, lowest `rank` on ties; mark it done; for each pair with a remaining partner whose current score is finite, `score = static_cast<S>(static_cast<double>(score) * factor)`. Returns the decayed scores in row order. O((n + m) log n) with a lazy max-heap. Preconditions checked in `checks.hpp` style (`rank` a permutation, indices in range).
- Produces (bindings): `_core.sv_reselect_f32(scores, rank, i, j, factor)` and `_core.sv_reselect_f64(...)`, GIL released.
- Produces (Python): `semantics="supervision"` (default) = 0.33 rule; `semantics="supervision_0_32"` = the current code path, unchanged; accepted by `fpp.soft_nms` (HBB, OBB, `masks=`, `keypoints=`) and `merge_tiles(method="soft_nms")`. Factor per pair, in NumPy: `np.exp(-(v ** 2) / sigma)` with `v` in the dtype supervision 0.33 gives that geometry's overlap matrix (`box_iou_batch` keeps float32 for float32 boxes; oriented and mask overlaps are float64). Score dtype as supervision 0.33: `np.result_type(boxes, scores, np.float64)` without classes, `np.result_type(boxes, scores, categories)` with them; the native API's classes are int64, so float64.

- [ ] **Step 1: Failing tests.** C++ `test_soft_nms.cpp`: `sv_reselect` on 3 rows where the first selection lowers row 1 below row 2, so row 2 is selected next and decays row 1 again (hand-computed values). Python `test_soft_nms_cases.py`: `test_reselect_tie_after_decay` (rows 1 and 2 end equal after the first decay: row with lower sorted position is selected and decays the other; expected scores written out), `test_reselect_small_inputs` (n=0 → float64 `(0,)`; n=1 → the score as float64; `score_threshold` equal to a decayed score drops that row), `test_supervision_0_32_unchanged` (existing pinned values with `semantics="supervision_0_32"`). Goldens: compare `fpp.soft_nms(..., semantics=versions.sv_soft_semantics())` with the installed supervision for boxes, corners and masks (bits and dtype), and `merge_tiles(method="soft_nms")` with a real `InferenceSlicer` the same way.
- [ ] **Step 2:** Run in `/tmp/upvenv`: the 48 + 72 + 14 + 12 trial-run soft-NMS goldens and the new tests fail.
- [ ] **Step 3:** Implement `sv_reselect` and its bindings; in `_soft_nms.py` add `_sv_reselect_decayed(b, s, c, metric_code, sigma, score_dtype)` and the OBB twin reusing `sv_pairs_*` / `sv_obb_pairs_*` and the tie `rank` already computed for the 0.32 rule; in `_mask_merge.run_soft_nms` branch on the semantics with the same loop over `_overlapping_pairs` (`ov > 0`). Read supervision 0.33.1 `_soft_nms_decay_from_iou_matrix` and the three kernels for the exact operand dtypes before writing the factor line.
- [ ] **Step 4:** Both envs pass `tests/python/golden -k soft` and `tests/python/test_soft_nms_cases.py`; C++ tests pass; `/tmp/v126` passes `tests/python/test_soft_nms_cases.py` and the soft goldens.
- [ ] **Step 5:** Commit `feat: soft-NMS follows supervision 0.33 (re-selection); semantics="supervision_0_32" keeps the old rule`.

### Task 5: `fastpipo.supervision` on both versions

**Files:**
- Modify: `python/fastpipo/supervision.py`, `tests/python/golden/test_adapter_supervision.py`, `test_adapter_supervision_soft_wbf.py`, `test_adapter_supervision_obb_soft.py`, `test_adapter_supervision_masks.py`, `test_compact_mask_bridge.py`, `test_pairwise_iou_golden.py` (compact mask case), `test_tiling_golden.py` (slicer import path)

**Interfaces:**
- Consumes: Task 4 semantics values.
- Produces (private, in `supervision.py`): `_sv_release() -> tuple[int, ...]` (same parsing as `versions.release`, cached), `_sv_soft_semantics() -> str`, `_sv_kernel(name: str) -> Callable` for `"box_soft"`, `"obb_soft"`, `"mask_soft"`, `"box_wbf"`: on ≥ 0.33.0 the private kernels `supervision.detection.overlap.nms._box_soft_non_max_suppression`, `_oriented_box_soft_non_max_suppression`, `_mask_soft_non_max_suppression` and the WBF one the 0.33.1 public wrapper targets; on 0.32.3 the public functions of `supervision.detection.utils.iou_and_nms`. `OverlapMetric` and `CompactMask` come from the top-level `supervision` module in both versions.
- Produces (public, same names): `with_nms(detections, threshold=0.5, class_agnostic=False, overlap_metric="IOU", *, overlap_on=None)`, `with_nmm(..., *, overlap_on=None)`, `with_soft_nms(detections, sigma=0.5, class_agnostic=False, score_threshold=None, *, overlap_metric=None, overlap_on=None)`. On 0.32.3 a non-`None` `overlap_on` or `overlap_metric` (soft) raises `TypeError("with_soft_nms() got an unexpected keyword argument 'overlap_on'")` in the reference's wording. `overlap_on="box"` decides on corners or `xyxy` and carries masks; `"mask"` without masks raises the reference's `ValueError`; delegated calls forward `overlap_on`.
- Produces: `to_compact_mask` with FastPiPo's own RLE encoder (`_rle_counts(crop: np.ndarray) -> np.ndarray[int32]`: column-major run lengths starting with a zero run, as `CompactMask.crop()` decodes).

- [ ] **Step 1: Failing tests** (in the golden adapter files, both versions): `test_sv_rule_parses_version_strings` (monkeypatch the metadata version: `"0.33.0rc1"` → `"supervision"`, `"0.32.3.post1"` → `"supervision_0_32"`); `test_with_soft_nms_inf_delegates_without_warning` (an infinite confidence: result equals `det.with_soft_nms(...)`, and `warnings.catch_warnings(); simplefilter("error")` raises nothing from FastPiPo's call); `test_overlap_on_errors_follow_installed`; `test_array_drop_ins_do_not_warn` (the three soft functions and `box_weighted_box_fusion` on empty and normal input under `simplefilter("error", category=Warning)` filtered to supervision's warning class); `test_to_compact_mask_round_trip` (random crops: `to_compact_mask(crops).crop(i)` equals `crops.crop(i)` for every i, empty crops included). Existing soft goldens compare with the installed version's methods (bits and dtype, fractional categories included).
- [ ] **Step 2:** Run in `/tmp/upvenv`: the trial-run adapter failures (16 + 12 + 8 + 16 + 3 + 2 + 1 + the edge cases) and the new tests fail.
- [ ] **Step 3:** Implement. Rule pick: `_soft_nms(..., semantics=_sv_soft_semantics())` and the mask path's semantics; dtype from the installed version's rule (for float categories on ≥ 0.33.0, `np.result_type(boxes, scores, categories)`). Replace every deprecated import (`iou_and_nms`, `detection.compact_mask`) with the top-level names or `_sv_kernel`. Keep `sv.OverlapFilter.NONE` as the member.
- [ ] **Step 4:** Both envs pass `tests/python/golden -k "supervision or compact or pairwise or tiling or slicer"`; the full golden folder in `/tmp/upvenv` shows no `SupervisionWarnings` from `python/fastpipo` (`-W error::DeprecationWarning` is not enough: check the warnings summary names no FastPiPo file).
- [ ] **Step 5:** Commit `feat: supervision drop-in follows the installed version (0.32.3 or 0.33), overlap_on, no deprecated imports`.

### Task 6: Pins, legacy job, benchmarks

**Files:**
- Modify: `requirements-test.txt`, `requirements-ml.txt`, `requirements-bench.txt`, `benchmarks/requirements-quick.txt`, `.github/workflows/ci.yml`, `.github/workflows/upstream.yml`, `benchmarks/suites/fusion.py` and any suite or harness file importing a deprecated supervision path (`git grep -n "iou_and_nms\|detection.compact_mask\|tools.inference_slicer" benchmarks`), `tests/python/test_bench_*.py` if they pin versions
- Create: `requirements-legacy.txt`

**Interfaces:**
- Produces: `requirements-legacy.txt` = the test tools of `requirements-test.txt` (pytest, hypothesis, numba, ensemble-boxes 1.0.11, shapely, opencv-python 5.1.0.95) plus the six old pins and scipy 1.18.1, with the CPU torch extra index; header comment says it is for `golden-legacy` only.
- Produces: CI job `golden-legacy` (`ubuntu-24.04`, Python 3.12, `numpy<2.6`, `FASTPIPO_REQUIRE_REFERENCES=all`, `HF_HUB_OFFLINE=1`, `YOLO_OFFLINE=1`; same model cache steps as `golden-ml`; mmpose and rtmlib wheel downloads as in `upstream.yml`; runs `python -m pytest tests/python/golden tests/python/reference -q`). `package` or the release workflow does not depend on it.
- `requirements-bench.txt`: SAHI 0.14.2, supervision 0.33.1, Ultralytics 8.4.231, torch 2.11.0 / torchvision 0.26.0 with the comment from design "torch for the benchmarks".

- [ ] **Step 1: Failing check.** `python -c` script in `/tmp/check_pins.py` (not committed) that parses the five requirement files and asserts the Global Constraints versions; run: fails.
- [ ] **Step 2:** Edit the pins, add the job (copy `golden-ml`'s caching steps; yaml checked with `python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/ci.yml'))"`), update the `upstream.yml` comment, move the benchmark imports to non-deprecated paths (top-level names, or the version-aware helper pattern of Task 5 inlined in the harness; benchmarks must not import `tests/`).
- [ ] **Step 3:** `/tmp/check_pins.py` passes. Install the bench pins into the spike env (`pip install sahi==0.14.2 supervision==0.33.1 ultralytics==8.4.231`, torch stays) and run `python benchmarks/run.py run --suite quick --smoke --out /tmp/smoke18`, `python benchmarks/run.py data --check`, `python benchmarks/run.py page --check`: exit 0.
- [ ] **Step 4:** Commit `ci: pin the newest references, add golden-legacy on the old pins; benchmarks on the new references (torch 2.11 stays)`.

### Task 7: Docs, decisions, version 0.18.0

**Files:**
- Modify: `docs/semantics.md`, `docs/decisions.md`, `docs/architecture.md` (soft-NMS loop location), `.kiro/steering/product.md`, `tech.md`, `structure.md`, `README.md`, `CHANGELOG.md`, `pyproject.toml`, `CMakeLists.txt`, `benchmarks/README.md` (reference versions), `CONTRIBUTING.md` (if it names test envs)

- [ ] **Step 1:** `docs/semantics.md`: new "Reference versions" section (table: rule → verified versions → option for the old one; the drop-in version rule with the 0.33.0 boundary and version parsing; the supervision ≥ 0.36 note); the supervision soft-NMS section describes both rules; torch bilinear note (2.15 index rule, AVX2/AVX-512 capability, ulp bound for older torch); Ultralytics `max_det` and the CUDA batched NMS limit.
- [ ] **Step 2:** `docs/decisions.md` rows dated 10 Dec 2026: policy ข (both rules), approach 1, SAHI default, supervision soft-NMS default and `supervision_0_32`, the drop-in's silent delegation, torch exception, Ultralytics `max_det` (three functions), `golden-legacy`, new pins, benchmarks on torch 2.11 (supersedes nothing; refers to the 2 Dec 2026 driver rows).
- [ ] **Step 3:** Steering, README, `benchmarks/README.md`: reference versions and bit-exact claims name both versions where both are supported; `structure.md` lists `requirements-legacy.txt`, `tests/python/golden/versions.py`, the `golden-legacy` job and version 0.18.0; `tech.md` "Reference versions" line and CI table.
- [ ] **Step 4:** CHANGELOG `## 0.18.0 (unreleased)`: Added (`semantics="supervision_0_32"`, `overlap_on=`, `overlap_metric=` on `with_soft_nms`, `golden-legacy`), Changed (each default with the argument that restores it: `recheck_match=True`, `semantics="supervision_0_32"`, `max_det=300`; bilinear index), Fixed (no deprecated supervision imports, `to_compact_mask` on 0.33). Version 0.18.0 in `pyproject.toml` and `CMakeLists.txt`; `tools/check_dist.py` passes on a fresh build.
- [ ] **Step 5:** `git grep -n "0\.32\.3\|0\.14\.1\|8\.4\.222\|2\.11\.0\|5\.26"` outside `.kiro/specs/v0.1*`–`v0.17*`, `docs/decisions.md` old rows and `CHANGELOG.md` old entries: every remaining hit is a deliberate "old version" mention.
- [ ] **Step 6:** Commit `docs: v0.18 reference versions; version 0.18.0`.

### Task 8: Verification

- [ ] **Step 1:** Full suite in `/tmp/upvenv` and in `/tmp/mlvenv` (each about 25 minutes, run in the background): 0 failed, skips only the ones the env lacks a runtime for.
- [ ] **Step 2:** Full suite in the spike env (bench pins, GPU torch 2.11) and `tests/python` minus model goldens in `/tmp/v126`: 0 failed.
- [ ] **Step 3:** C++ tests (Release and the sanitizer flags of `cpp-sanitizers`), clang-format, clang-tidy, mypy; CMake consumer `tests/cmake/run_consumer.sh`; fresh clone builds wheel and sdist and `tools/check_dist.py` passes.
- [ ] **Step 4:** Report the counts and anything skipped; the user pushes and runs CI.
