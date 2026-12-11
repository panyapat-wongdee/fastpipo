# v0.20 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the agent instructions work for any coding agent, then remove FastPiPo's weak speed rows (A) and
shrink its own share of the end-to-end pipelines (B), bit for bit, and publish the new numbers.

**Architecture:** Part 1 is a file move plus one condensed `AGENTS.md`. Part 2 is profile-first: every speed task
starts by recording where the time goes (a `cProfile` / `perf` note in the task's commit message), changes only
FastPiPo code, and is proven by the existing golden tests plus a new equality test for any new code path. Part 3 reruns
only the touched benchmarks and renders the page from the v0.20 and v0.19 runs together.

**Tech Stack:** C++17, nanobind, NumPy, pytest, Catch2, the `benchmarks/run.py` harness.

**Spec:** `specs/v0.20-speed/design.md`

## Global Constraints

- Bit-exact with every reference as today; a golden test is never loosened.
- No API change; a new optional parameter only with a decision row, and only if a target cannot be met otherwise.
- `docs/decisions.md` is append-only.
- SIMD only through `include/fastpipo/detail/cpu.hpp` dispatch, with a scalar baseline tested against it.
- Required validation stays on every path: NaN/inf `ValueError`, `TypeError` vs `ValueError`, debug log on copies.
- `AGENTS.md` < 32,768 bytes.
- Target A: ≥ 2× vs the row's reference for every case whose reference takes ≥ 1 ms; below 1 ms, cut fixed cost and
  state what is left. Target B: FastPiPo's own time in the pipeline at most half of v0.19. A missed target gets a
  measured reason in the benchmark's `notes=` and a decision row.
- Existing benchmark variants keep what they measure; only new variants may be added.
- No push, tag or release (the developer pushes; no release until the developer says so).
- Commit identity: Panyapat Wongdee <panyapat_wongdee@hotmail.com>.

## Review Focus

- Ties and negative zero in `row_argmax` (first maximum, `-0.0 == 0.0`): the fused kernel must return the same index
  as `np.argmax` on rows with equal maxima, all-negative rows and a row of one element. Test in Task 3.
- ViTPose joints at location -1 read wrapped indices inside their own box (decision D4 of v0.15): a batched DARK must
  wrap per box, not across the batch. Test in Task 4.
- Input that is not float32 C-contiguous (float64, strided, lists) on every path whose validation was trimmed: still
  converted, logged and checked. Test in Task 2.
- NaN in the middle of a large SimCC batch after the finite check is fused into the argmax: still `ValueError`, and no
  partial result. Test in Task 3.
- Empty input (N = 0, `(0,)`) on every function touched by Tasks 2 to 7 keeps returning the empty result. Covered by
  the existing `test_edge_cases.py`; Task 2 adds the touched functions where missing.

---

### Task 1: Agent-neutral repository

**Files:**
- Create: `AGENTS.md`, `CLAUDE.md`, `tests/python/test_agent_files.py`
- Move: `.kiro/specs/*` → `specs/*` (`git mv`); delete `.kiro/steering/` (content goes to `AGENTS.md` and `docs/architecture.md`)
- Modify: `docs/architecture.md` (new section "Source layout": the per-file map of `structure.md`), `pyproject.toml`
  (`sdist.exclude`: `specs`, `AGENTS.md`, `CLAUDE.md` instead of `.kiro`), `tools/check_dist.py`
  (`WHEEL_FORBIDDEN_PREFIXES`: `specs/` instead of `.kiro/`, plus the two files), `python/fastpipo/_oriented_fusion.py:3`,
  `tests/python/test_v010_api.py:1`, `CONTRIBUTING.md`, `docs/decisions.md` (append rows)

**Interfaces:**
- Produces: `AGENTS.md` sections in this order: Product (selling point, scope, naming), Roadmap, Tech stack and
  conventions, Layout (directory level) and layout rules, Semantics (pointer to `docs/semantics.md`), Repo hygiene.
  Later tasks update "Selling point" and "Roadmap" there.

- [ ] **Step 1: Write the failing tests** in `tests/python/test_agent_files.py` (module `pytestmark` skipif when
  `AGENTS.md` is missing, as `test_docs_hook.py` does):
  - `test_agents_md_fits_codex_default`: `(ROOT / "AGENTS.md").stat().st_size < 32768`
  - `test_claude_md_imports_agents_md`: first non-empty line of `CLAUDE.md` is `@AGENTS.md`
  - `test_agents_md_has_no_kiro_syntax`: no `#[[`, no leading `---` front matter
  - `test_no_live_kiro_paths`: `git ls-files` minus `docs/decisions.md`, `CHANGELOG.md` and `specs/**` contains no
    `.kiro/` string, and `.kiro/` is not tracked
- [ ] **Step 2: Run** `pytest tests/python/test_agent_files.py -v`. Expected: 4 FAIL.
- [ ] **Step 3: Write `AGENTS.md`** from the four steering files. Keep every rule; condense by dropping the per-file
  tree (moved to `docs/architecture.md` "Source layout") and repeated wording. Roadmap text: v0.20 this spec (in
  progress), v0.21 multithreading, v0.22 upstream work with SAHI and supervision, 1.0 when the developer decides, no
  release until the developer says so. Rule "leave the repo maintainable without Kiro" becomes "without any agent".
  `CLAUDE.md`: `@AGENTS.md` and nothing else unless a Claude-only rule exists.
- [ ] **Step 4: Move specs and fix references** (`git mv .kiro/specs/<name> specs/<name>` for all 22, then
  `git rm -r .kiro/steering`); update the files listed above. `mkdocs build --strict` must still pass (the new
  architecture section uses code spans, not links, for paths).
- [ ] **Step 5: Append decision rows** (date 11 Dec 2026): agent instructions move to `AGENTS.md` / `CLAUDE.md`, specs
  to `specs/` (old rows keep `.kiro/specs/...` paths, read them as `specs/...`); roadmap v0.20 / v0.21 / v0.22, 1.0
  postponed; release postponed until the developer says so (replaces "released together after v0.19").
- [ ] **Step 6: Verify** `pytest tests/python/test_agent_files.py tests/python/test_docs_hook.py -v` PASS,
  `python tools/check_dist.py` on a fresh `python -m build` PASS, `NO_MKDOCS_2_WARNING=1 mkdocs build --strict` PASS.
- [ ] **Step 7: Commit** `agents: AGENTS.md and CLAUDE.md for any agent; specs move to specs/; .kiro removed`.

### Task 2: Fixed cost per call

**Files:**
- Create: `benchmarks/suites/overhead.py` (benchmark `overhead.call.synthetic`, level `postprocess`, needs `("cpu",)`)
- Modify: `benchmarks/suites/__init__.py` (register), the entry points the probe shows above 30 µs at N = 10 — expected
  `python/fastpipo/_api.py` (`nms`, `greedy_nmm`), `python/fastpipo/_tiling.py` (`tile_grid`, `crop_tiles`),
  `python/fastpipo/_checks.py`
- Test: `tests/python/test_overhead_paths.py`

**Interfaces:**
- Produces: `overhead.call.synthetic` with one case per public function of `fastpipo.__all__` that takes boxes, maps
  or images, N = 10, variant `fpp_<function>`, check `unchecked`.

- [ ] **Step 1: Write the benchmark** and run `python benchmarks/run.py run overhead.call.synthetic --out /tmp/oh0`;
  save the table as the "before" in the commit message.
- [ ] **Step 2: Write the failing-path tests** in `tests/python/test_overhead_paths.py`, parametrized over every
  function changed in Step 4: float64, strided, list and int input give the same result as float32 C-contiguous
  input; NaN raises `ValueError`; a bool array raises `TypeError`; `(0,)` returns the empty result; the debug log
  message on a copy is still emitted (`caplog`, level DEBUG).
- [ ] **Step 3: Run them** on the current code. Expected: PASS (they pin today's behavior before the change).
- [ ] **Step 4: Cut the fixed cost** where the probe shows it (for example one `np.asarray` instead of several
  conversions, a single combined finite check, no `dataclass` re-validation on internal construction). Keep every
  check of the Global Constraints.
- [ ] **Step 5: Verify** `pytest tests/python -x -q` (all suites via `/tmp/verify19.sh`) PASS; rerun the benchmark
  into `/tmp/oh1` and put before/after in the commit message. `merge.nms_kernel.real` class-agnostic at 150 boxes
  must be faster than SAHI numba (0.30 ms in v0.19).
- [ ] **Step 6: Commit** `perf: lower the fixed cost per call of <functions>`.

### Task 3: SimCC decoding and `row_argmax`

**Files:**
- Modify: `include/fastpipo/decode/pose.hpp`, `src/core/pose.cpp`, `src/bindings/module.cpp`,
  `python/fastpipo/_top_down.py` (`decode_simcc`, `_prepare_simcc`, `_row_argmax`)
- Test: `tests/cpp/test_pose.cpp`, `tests/python/test_decode_simcc_fused.py` (new)

**Interfaces:**
- Produces: C++ `bool row_argmax_finite(const T* a, std::size_t rows, std::size_t cols, std::int64_t* index, T* value)`
  for `T` = float, double: one pass per row computing the first maximum and its index, returning false on any NaN/inf
  (outputs then unspecified). Bound as `_core.row_argmax_finite_f32` / `_f64` returning `(index, value)` or raising
  `ValueError`. The existing `row_argmax_*` stays (used by `decode_vitpose`).

- [ ] **Step 1: Write failing C++ tests**: `row_argmax_finite` equals `row_argmax` on random rows, rows with ties
  (first index wins), all-negative rows, `-0.0`/`0.0` ties, cols = 1, cols not a multiple of the lane count; returns
  false for a NaN or inf at the first, a middle and the last position; the AVX2 path equals the baseline path.
- [ ] **Step 2: Write the failing Python test**: `decode_simcc` with a NaN at row 1,000 of a 4,000-row batch raises
  `ValueError` mentioning `simcc_x` (and `simcc_y` for the second input).
- [ ] **Step 3: Run** the C++ tests and the Python test. Expected: compile failure / FAIL.
- [ ] **Step 4: Implement** the fused kernel through the existing dispatch; `decode_simcc` skips the separate finite
  scan for float32/float64 C-contiguous input and calls the fused kernel. Profile first; if the row loop is still
  below the target, try a single pass that tracks max and index per lane.
- [ ] **Step 5: Verify** C++ tests, `tests/python/golden/test_decode_simcc_golden.py`, the full suite PASS;
  `python benchmarks/run.py run top_down.kernel.synthetic top_down.full.synthetic --out /tmp/td1`. Target:
  `decode_simcc` ≥ 2× at N ≥ 8 (rtmlib ≥ 1.5 ms there), `row_argmax` ≥ 2× vs NumPy.
- [ ] **Step 6: Commit** `perf: decode_simcc reads each SimCC row once (fused finite check and argmax)`.

### Task 4: ViTPose decoding, rtmlib rule

**Files:**
- Modify: `python/fastpipo/_top_down.py` (`_blur`, `_dark_row` → `_dark_batch`, `decode_vitpose`)
- Test: `tests/python/test_top_down_dark.py` (new), golden `tests/python/golden/test_decode_vitpose_golden.py`

**Interfaces:**
- Produces: `_dark_batch(blurred: np.ndarray (N, K, H, W) float32, coords: np.ndarray (N, K, 2) float32) -> np.ndarray (N, K, 2)`,
  equal to `np.stack([_dark_row(blurred[i], coords[i]) for i in range(N)])`.

- [ ] **Step 1: Write failing tests**: `_dark_batch` equals the per-box stack bit for bit (`np.array_equal` and equal
  bytes) on random maps with N = 1, 3, 17, including joints at -1 at the first and last joint of a box; the batched
  blur (one `cv2.GaussianBlur` per box on channels-last `(H, W, K)`, or the per-map call if that differs) equals the
  per-map call bit for bit on K = 17 and K = 133 (skip without cv2).
- [ ] **Step 2: Run.** Expected: FAIL (`_dark_batch` missing).
- [ ] **Step 3: Implement** `_dark_batch` with per-box offsets in the flat index so a -1 joint wraps inside its own
  box; keep `_dark_row` for the test. Use the batched blur only if Step 1 shows it bit-equal; otherwise keep per-map
  calls and record that in the benchmark note.
- [ ] **Step 4: Verify** goldens and full suite PASS; rerun `top_down.full.synthetic`. Target ≥ 2× vs rtmlib at N ≥ 8,
  or the note states the measured share of `cv2.GaussianBlur`.
- [ ] **Step 5: Commit** `perf: decode_vitpose refines all boxes in one pass`.

### Task 5: Oriented fusion share of the TTA pipeline

**Files:**
- Modify: `python/fastpipo/_oriented_fusion.py`, `src/core/oriented_fusion.cpp`, `include/fastpipo/algorithms/oriented_fusion.hpp`, `src/bindings/module.cpp` as the profile shows
- Test: `tests/cpp/test_oriented_fusion.cpp`, goldens `tests/python/golden/test_wbf_oriented*`

- [ ] **Step 1: Profile** `weighted_boxes_fusion_rotated` and `_quadrangle` on the fusion-only inputs of
  `fusion.oriented.e2e.tta` (P0897; v0.19: 51.4 ms and 55.4 ms) with `cProfile`; record the split between C++ steps
  and the NumPy calls kept for exactness.
- [ ] **Step 2: Write a failing test** for any new C++ step (equal to the NumPy expression it replaces, bit for bit,
  on the inputs of `tests/python/golden/test_wbf_oriented_edges_golden.py`). A NumPy call whose bits cannot be
  reproduced in C++ stays and is named in the note.
- [ ] **Step 3: Implement**, then **verify** goldens (rotated, quadrangle, tied scores) and full suite PASS.
- [ ] **Step 4: Rerun** `fusion.oriented.postprocess.wbf fusion.oriented.e2e.tta`. Target: fusion-only time ≤ 26 ms
  (rotated) and ≤ 28 ms (quadrangle) on P0897.
- [ ] **Step 5: Commit** `perf: oriented fusion <what moved>`.

### Task 6: Mask NMM share of the slicer pipeline

**Files:**
- Modify: `python/fastpipo/_mask_merge.py`, `python/fastpipo/supervision.py` (`with_nmm` mask path), `src/core/masks.cpp` as the profile shows
- Test: `tests/python/golden/test_mask_merge_golden.py`, `tests/python/golden/test_adapter_supervision_masks.py`

- [ ] **Step 1: Profile** `fastpipo.supervision.with_nmm` on the `compact=False` merge-only case of
  `masks.e2e.inference_slicer` (v0.19: 199 ms vs supervision's 828 ms); record where the time goes (expected: dense
  mask overlap, mask union, copies of `(N, H, W)` bool arrays).
- [ ] **Step 2: Write a failing test** for any new kernel or path (equal to the old path, bit for bit, on dense and
  compact masks, empty masks, one mask, masks touching the image edge).
- [ ] **Step 3: Implement**; **verify** mask goldens and full suite PASS.
- [ ] **Step 4: Rerun** `masks.e2e.inference_slicer`. Target: merge-only ≤ 100 ms for `compact=False`.
- [ ] **Step 5: Commit** `perf: with_nmm on dense masks <what changed>`.

### Task 7: SAHI drop-in conversion

**Files:**
- Modify: `python/fastpipo/sahi.py` (the `ObjectPrediction` ↔ array conversion of `Fast*Postprocess`)
- Test: `tests/python/golden/test_adapter_sahi.py`, `test_adapter_sahi_methods.py`

- [ ] **Step 1: Profile** `FastGreedyNMMPostprocess` on the `merge.greedy_nmm_postprocess.real` inputs (v0.19:
  `fpp_adapter` 2.2–20.5 ms vs `fpp_array` 0.6–3.3 ms); record the split (reading attributes, building the result
  list).
- [ ] **Step 2: Write a failing test** if the conversion gains a new path: the result list equals SAHI's, object
  identity of kept predictions preserved where SAHI preserves it, merged predictions equal field by field.
- [ ] **Step 3: Implement**; **verify** SAHI goldens (numpy and numba backends, masks drop-in) and full suite PASS.
- [ ] **Step 4: Rerun** `merge.greedy_nmm_postprocess.real tiling.sliced_sahi.imgsz640_bs8 tiling.sliced_sahi.imgsz1280_bs1`.
  Target: `fpp_adapter` minus `fpp_array` at most half of v0.19 on every case.
- [ ] **Step 5: Commit** `perf: SAHI drop-in converts predictions <how>`.

### Task 8: The v0.20 measurement and the claims

**Files:**
- Create: `benchmarks/results/v0.20/` (JSON of the rerun benchmarks)
- Modify: `.gitignore` (`!benchmarks/results/v0.20/`), `docs/benchmarks.md` (rendered), `benchmarks/README.md`
  (claim inventory), `README.md`, `docs/guide/*.md`, `AGENTS.md` ("Selling point"), benchmark `notes=` of any missed
  target, `CHANGELOG.md` (0.20.0, undated), `pyproject.toml` and `CMakeLists.txt` version 0.20.0, `docs/api/`
  (regenerated), `docs/decisions.md`

- [ ] **Step 1: Run** on the measuring machine, with the v0.19 pins and the busy rule:
  `python benchmarks/run.py run overhead.call.synthetic merge.nms_kernel.real tiling.tile_grid_crop.synthetic
  top_down.kernel.synthetic top_down.full.synthetic fusion.oriented.postprocess.wbf fusion.oriented.e2e.tta
  masks.e2e.inference_slicer merge.greedy_nmm_postprocess.real tiling.sliced_sahi.imgsz640_bs8
  tiling.sliced_sahi.imgsz1280_bs1 --out benchmarks/results/v0.20`. Expected: 0 mismatches, 0 busy.
- [ ] **Step 2: Render** `python benchmarks/run.py page benchmarks/results/v0.20 benchmarks/results/v0.19 --out docs/benchmarks.md`
  and check every table names its run; `page --check` PASS.
- [ ] **Step 3: Compare with the targets** of the Global Constraints, row by row. For each miss: a measured reason in
  the benchmark's `notes=` and a decision row.
- [ ] **Step 4: Update the claims** to the v0.20 numbers (citing `benchmarks/results/v0.20/`), the CHANGELOG, the
  version, `python tools/gen_api.py`; keep "do not pitch fast NMS / CPU speed".
- [ ] **Step 5: Verify** all four suites and C++ (`/tmp/verify19.sh`), `gen_api.py --check`, `page --check`,
  `mkdocs build --strict`, `tools/check_dist.py` PASS.
- [ ] **Step 6: Commit** `bench, docs: v0.20 measurement and claims; version 0.20.0`.
