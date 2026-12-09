# v0.17 Benchmark Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `benchmarks/python/` with a feature-organized suite behind one CLI (`python benchmarks/run.py list|fetch|run|page|data`), a catalogue of every external input rendered to `benchmarks/DATA.md`, a CPU `quick` suite and a CI smoke run, as version 0.17.0 (unreleased); no timed results are committed.

**Architecture:** Approach 2 of the design. The timing protocol (`interleaved`, `summarize`, `env_info`) and the reference helpers move unchanged into `benchmarks/harness/`; each benchmark becomes one function registered with `@benchmark` in a feature file under `benchmarks/suites/`; the runner checks equality, times, and writes one JSON per benchmark into a run directory; the page and `DATA.md` are generated. Old scripts are ported one suite at a time, compared once with their old JSON, then deleted together with the old results.

**Tech Stack:** Python 3.10+ (no `tomllib`), NumPy ≥ 1.26, pytest; references SAHI 0.14.1, supervision 0.32.3, ensemble-boxes 1.0.11, powerboxes 0.3.1, Ultralytics 8.4.222, torch 2.11.0 / torchvision 0.26.0, transformers 5.26.0, rtmlib 0.0.16, MONAI 1.6.2.

**Spec:** `.kiro/specs/v0.17-benchmark-suite/design.md` (section names below refer to it).

## Global Constraints

- The library does not change: no file under `python/fastpipo/`, `include/`, `src/` changes, except the version string. No golden criterion changes.
- Timing protocol unchanged: `interleaved()` rotation, gc handling, warm-ups, median and p95, the `noisy` flag; FastPiPo single-threaded; reference thread counts recorded. Every FastPiPo result is compared with its reference before it is timed (the ported benchmark keeps the old script's comparison rule: bit for bit, set of rows for ties, ambiguous pairs counted).
- `tech.md` benchmark rules: three levels reported separately; SAHI baseline = numba backend, warmed up, selected with `set_postprocess_backend("numba")`; "vs auto" a separate labeled variant; powerboxes for NMS; torchvision `batched_nms` labeled a different algorithm; domain-trained models for box counts.
- Dependencies point one way: `tests/` may import `benchmarks.harness`; nothing under `benchmarks/` imports `tests/`.
- No data, weights, captures or AGPL code in the repository. Inputs live under `FASTPIPO_BENCH_DATA` (default `~/.cache/fastpipo-bench`, via `Path.home()`; on Windows `%LOCALAPPDATA%\fastpipo-bench`). Nothing is downloaded without `--accept-license` or an interactive yes; stdin closed means no.
- Licenses and checksums in the catalogue are copied from the source (its page or file), never guessed; an entry whose license cannot be found is `fetch="manual"` with the reason in `steps`.
- `docs/decisions.md`: append rows only. Never push, tag or release. Commit with `git -c user.name="Panyapat Wongdee" -c user.email="panyapat_wongdee@hotmail.com" commit`. English only. No `secret/`, home paths, weights, datasets or `semantic-review/` in commits.
- Environment: `export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH` in every shell; inputs already on this machine under `~/datasets` (VisDrone, DOTA8, DOTAv1, LUNA16, THUMOS14, models) may be linked into the cache instead of re-downloaded, but every catalogue checksum must be computed from the real download source's file. Golden env `/tmp/mlvenv` via `/tmp/ml_tests.sh`; NumPy 1.26 env `/tmp/v126` via `/tmp/sync126.sh`; full suite `/tmp/run_full.sh` (background). Write helper scripts to `/tmp/*.py`.
- `python -m mypy` stays clean (its scope is `python/fastpipo`, unchanged); `tests/python/test_typing.py` passes.

## Review Focus

- A contributor on Windows or macOS: `env_info()` today reads `/proc/cpuinfo` and calls `os.getloadavg()` (absent on Windows); it must record `None` (or the platform's own CPU name) and never raise (Task 2: `test_env_info_portable`).
- A benchmark whose input is missing: `run` skips it, prints the missing catalogue id and the exact `fetch` command, and exits 0; a reference mismatch exits 1 and names the case (Task 3: `test_run_skips_missing_input`, `test_run_mismatch_exits_nonzero`).
- An interrupted or corrupted download: the partial file never stays in place under its final name, a checksum mismatch deletes it and exits non-zero naming expected and actual sha256, and the next `fetch` starts clean (Task 4: `test_fetch_checksum_mismatch`, `test_fetch_partial_not_final`).
- `fetch` with stdin closed and no `--accept-license`: prints the license and refuses, no download, no hang (Task 4: `test_fetch_refuses_without_acceptance`).
- A derived input built with another torch / CUDA / Ultralytics version or device: rebuilt, not reused (Task 4: `test_derived_key_changes_rebuild`).

---

### Task 1: Claim inventory and old-result baseline

**Files:**
- Create: `benchmarks/CLAIMS.md` (temporary working file; its content moves into `benchmarks/README.md` in Task 11)

**Interfaces:**
- Produces: the port list used by Tasks 5–9. Each row: claim text, file and line (`README.md`, `.kiro/steering/product.md` "Selling point", `CHANGELOG.md`), old result file and the case or rows it came from, old script and the command that produced it, target suite and planned benchmark name (`<suite>.<what>.<input>`), and whether it is a limit row.

- [ ] **Step 1:** List every speed number (a ratio, "x"/"×", or a ms figure presented as a gain or a share) in `README.md`, the "Selling point" of `product.md`, and `CHANGELOG.md` entries 0.1.0–0.16.0. Include the limit rows named in design "What is ported".
- [ ] **Step 2:** For each, find the old JSON rows that back it (`benchmarks/results/*/`), the producing script and its command line (from that directory's README "Reproduce" section). A number with no backing JSON is marked `unbacked` (it still needs a benchmark).
- [ ] **Step 3:** Assign each to a suite file of design "Layout" and a benchmark name; list the excluded parts of design "What is ported" with the script that held them.
- [ ] **Step 4:** Check: every row has a target benchmark; `grep -cE "[0-9](\.[0-9]+)?(×|x)\b"` on the three files is covered row by row.
- [ ] **Step 5:** Commit `bench: claim inventory for the v0.17 port`.

### Task 2: Harness package and test imports

**Files:**
- Create: `benchmarks/harness/__init__.py`, `timing.py`, `report.py`, `references.py`, `synthetic.py`, `ultralytics_shim.py`, `ultralytics_payloads.py`; `tests/python/test_bench_harness.py`
- Delete: `benchmarks/datasets/` (moved), `tests/python/golden/ultralytics_shim.py` and `ultralytics_tiles_reference.py` (moved)
- Modify: every test that imports `benchmarks.datasets`, `datasets.synthetic`, `sahi_reference`'s `bench_common`, `ultralytics_shim` or `ultralytics_tiles_reference` (about 25 files, found with `git grep -n "datasets\|bench_common\|ultralytics_shim\|ultralytics_tiles_reference" tests`); `tests/python/golden/sahi_reference.py` (re-exports from `benchmarks.harness.references`); `tests/python/test_v010_api.py` (the `bench_obb` import: import the function it checks from where Task 6 will put it, or inline the call it checks); `tests/python/conftest.py` comment

**Interfaces:**
- Produces: `benchmarks.harness.timing`: `interleaved(variants, warmup, repeats, setups=None, sync_names=(), sync=None) -> dict[str, list[float]]`, `summarize(samples) -> dict`, `guarded_warmup(fn, args=(), limit_s=60.0) -> tuple[bool, float, str]`, `cuda_sync()`, `use_backend(name, fn)`; `benchmarks.harness.report`: `env_info() -> dict` (same keys as today plus `loadavg_end`, `os`, `fastpipo_version`), `write_json(obj, path) -> Path`, `read_json(path) -> dict`; `benchmarks.harness.references`: everything `bench_common.py` defines above line 398 except `load_model`, `load_image` (those go to `benchmarks.harness.models` in Task 5), same names and behavior; `benchmarks.harness.synthetic`: today's `benchmarks/datasets/synthetic.py`, same functions; `benchmarks.harness.ultralytics_shim` and `ultralytics_payloads`: today's two test files, same functions.
- Code is moved, not rewritten: `git mv` where a file moves whole; bodies unchanged except imports and the `env_info()` portability fix.

- [ ] **Step 1: Failing tests** in `test_bench_harness.py`: `test_env_info_portable` (monkeypatch `os.getloadavg` to raise `AttributeError` / `OSError` and `open("/proc/cpuinfo")` to raise `OSError`: `env_info()` returns a dict with `loadavg` and `cpu` set to `None` or a `platform.processor()` string, no exception); `test_interleaved_rotation` (three variants, 3 repeats: call order is A B C, B C A, C A B; 2 warm-ups are not in the samples); `test_summarize_noisy` (`[1, 1, 1, 10]` gives `noisy` per today's rule `p95 > 3 * median`).
- [ ] **Step 2:** Run `pytest tests/python/test_bench_harness.py -q`: FAIL (module missing).
- [ ] **Step 3:** Create the harness by moving code; fix `env_info()` (`getattr(os, "getloadavg", None)`, `OSError` guarded, CPU name falls back to `platform.processor()` or `None`). Keep `benchmarks/python/bench_common.py` as a thin re-export (it puts the repository root on `sys.path`, then imports from `benchmarks.harness`) of `benchmarks.harness` until Task 10 deletes the old scripts, so they still run for Tasks 5–9 comparisons.
- [ ] **Step 4:** Update every test import. Run `pytest tests/python/test_bench_harness.py -q` (PASS), then `pytest tests/python -q -x -p no:cacheprovider` in the spike env and `/tmp/ml_tests.sh tests/python/golden -q` (same pass and skip counts as `HEAD` before the change, recorded first by running both commands on a clean checkout).
- [ ] **Step 5:** Commit `bench: harness package; tests import synthetic sets and reference helpers from it`.

### Task 3: Registry, runner and `run.py list|run`

**Files:**
- Create: `benchmarks/harness/registry.py`, `benchmarks/harness/runner.py`, `benchmarks/run.py`, `benchmarks/suites/__init__.py`, `benchmarks/requirements-quick.txt`; tests in `tests/python/test_bench_harness.py`

**Interfaces:**
- Produces:
  - `Level = Literal["kernel", "postprocess", "end_to_end"]`.
  - `@dataclass(frozen=True) class Benchmark: name: str; level: Level; needs: tuple[str, ...]; suites: tuple[str, ...]; params: dict; quick_params: dict; smoke_params: dict; notes: str; fn: Callable[[Context], list[Case]]`.
  - `benchmark(*, name, level, needs=("cpu",), suites=("full",), params=None, quick_params=None, smoke_params=None, notes="")` decorator; registers into `REGISTRY: dict[str, Benchmark]`; duplicate name raises `ValueError`. `"full"` is always added to `suites`. `"quick"` is allowed only when `needs == ("cpu",)` (`ValueError` otherwise).
  - `needs` items: `"cpu"`, `"gpu"`, or a catalogue id (Task 4).
  - `@dataclass class Case: name: str; config: dict; variants: dict[str, Callable]; setups: dict[str, Callable] = {}; check: Callable[[], str] | None = None; sync_names: tuple[str, ...] = (); extra: Callable[[], dict] | None = None`. `check()` returns `"equal"` or `"ambiguous:<n>"` and raises `AssertionError` on a mismatch; `extra()` returns additional measured fields (for benchmarks that time inside a call, such as the slicer's filter share).
  - `@dataclass class Context: params: dict; device: str; smoke: bool; data: Callable[[str], Path]; threads: int`.
  - `load_suites() -> dict[str, Benchmark]` imports every module in `benchmarks.suites`.
  - `run_benchmarks(selected: list[Benchmark], *, out_dir: Path, mode: Literal["quick","full","smoke"], device: str, cli_params: dict) -> int` writes `out_dir/run.json` (suite or selection, mode, `env_info()`, start and end time, the catalogue ids and sha256 of inputs used) and `out_dir/<name>.json` (`benchmark`, `level`, `notes`, `config`, `cases: [{name, config, check, stats: {variant: summarize(...)}, extra}]`); in smoke mode `stats` hold one untimed-quality sample and `run.json` says `"mode": "smoke"`. Returns the exit code.
  - CLI: `run.py list [--suite S] [--missing]`; `run.py run (--suite quick|full | NAME_OR_GLOB...) [--smoke] [--device D] [--out DIR] [--param K=V ...]`. Default `--out`: `benchmarks/results/<UTC yyyymmdd-HHMMSS>-<hostname-hash8>-<mode>`; an existing directory is refused. `benchmarks/results/*/` run directories are git-ignored except ones a later version commits explicitly.
- `requirements-quick.txt`: the CPU references of the quick benchmarks (sahi==0.14.1, supervision==0.32.3, ensemble-boxes==1.0.11, numba, powerboxes==0.3.1, shapely, opencv-python-headless as needed); torch only if a quick benchmark needs it (prefer not).

- [ ] **Step 1: Failing tests:** `test_registry_rejects_duplicates`, `test_quick_requires_cpu_only`, `test_run_skips_missing_input` (a benchmark needing an absent catalogue id: skipped, stdout names the id and `python benchmarks/run.py fetch <id> --accept-license`, exit 0, no JSON for it), `test_run_mismatch_exits_nonzero` (a case whose `check` raises: exit 1, stdout names benchmark and case, the other benchmarks still run), `test_run_writes_reports` (two toy benchmarks in smoke mode: `run.json` and two JSON files with the fields above), `test_out_dir_exists_refused`. Toy benchmarks are registered in the test with a fresh registry (`registry.isolated()` context manager for tests).
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS; `python benchmarks/run.py list` prints an empty table without error.
- [ ] **Step 5:** Commit `bench: registry, runner and run.py`.

### Task 4: Catalogue, `fetch`, derived inputs and `DATA.md`

**Files:**
- Create: `benchmarks/harness/catalogue.py`, `benchmarks/harness/fetch.py`, `benchmarks/harness/derived.py`, `benchmarks/harness/data_md.py`, `benchmarks/DATA.md` (generated); tests in `tests/python/test_bench_harness.py`
- Modify: `benchmarks/run.py` (`fetch`, `data` subcommands), `.gitignore` (nothing new under the repo; the cache is outside it)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Source: id: str; name: str; version: str; kind: Literal["dataset","model","checkpoint","code","derived"]; url: str; license: str; license_url: str; citation: str; sha256: str; size_bytes: int; fetch: Literal["auto","manual"]; terms: str = ""; steps: str = ""; unpack: Literal["zip","tar.gz", None] = None; recipe: Recipe | None = None`.
  - `@dataclass(frozen=True) class Recipe: sources: tuple[str, ...]; builder: str  # "module:function"; key_libs: tuple[str, ...]  # e.g. ("torch", "ultralytics"); device: bool; spec: dict`.
  - `CATALOGUE: dict[str, Source]`; `cache_dir() -> Path` (`FASTPIPO_BENCH_DATA` or the default of Global Constraints).
  - `fetch(source_id, *, accept_license: bool, interactive: bool) -> Path`: downloads to `<cache>/<id>/.part-<random>`, verifies sha256, renames atomically, unpacks when `unpack` is set, writes `<cache>/<id>/.ok` with the sha256; an existing `.ok` with the right sha256 is a no-op. `code` kind clones at the pinned commit (`version`) with `git`. Google Drive sources use `gdown` only if importable, else they are `manual`.
  - `resolve(source_id, ctx) -> Path`: auto sources must be fetched already (no implicit download in `run`); derived sources are built on demand by `derived.build(source, ctx)` into `<cache>/derived/<id>/<key>/`, where `key` = sha256 over the source sha256s, `spec`, and for `key_libs` the installed versions, plus the device name when `device` is true.
  - CLI: `run.py fetch ID... | --all [--accept-license]`; `run.py data [--check]` writes `benchmarks/DATA.md` from the catalogue and the registry (the "used by" column), `--check` exits 1 when the file differs.
- Catalogue content: every input listed in design "Catalogue and DATA.md" plus any the ports in Tasks 5–9 find (those tasks add their entries); derived entries for the captured "real" sets and every mosaic (image lists copied from `run_day2.sh`, `run_step0.sh` and the v0.16 densest-by-annotation rule).

- [ ] **Step 1: Failing tests** (downloads served from a local `http.server` thread on a temp dir, or `file://` URLs): `test_fetch_refuses_without_acceptance` (stdin closed, `accept_license=False`: raises `SystemExit` with the license text printed, no file in the cache); `test_fetch_checksum_mismatch` (wrong sha256: exit non-zero, message has both hashes, `<cache>/<id>/` holds no final file and no `.ok`); `test_fetch_partial_not_final` (download interrupted by raising mid-stream: no final file; the next fetch succeeds); `test_fetch_idempotent` (second call does not download: server hit count stays 1); `test_derived_key_changes_rebuild` (monkeypatch the version of a `key_libs` lib: a second key directory is built, the first is left); `test_data_md_check` (a catalogue change makes `data --check` exit 1).
- [ ] **Step 2:** FAIL. **Step 3:** Implement; fill the catalogue for the inputs of design's table, with sha256 computed from each source's file (for files already in `~/datasets`, verify they are the source's file by size and, where the source publishes one, its checksum; otherwise download once to compute it). Record each license from its source page.
- [ ] **Step 4:** PASS; `python benchmarks/run.py data` writes `DATA.md`; `python benchmarks/run.py data --check` exits 0.
- [ ] **Step 5:** Commit `bench: catalogue, fetch with license acceptance, derived inputs, DATA.md`.

### Tasks 5–9: Port the suites

Each port task follows the same steps; the task lists its sources. The port list of each task is the Task 1 inventory rows assigned to its suite files.

**Common steps:**
- [ ] **Step 1:** Port each listed configuration of the old scripts into one `@benchmark` function per (what, input) pair: same inputs, thresholds, repeats and warm-ups as `params`; smaller `quick_params` for CPU synthetic benchmarks that join `suites=("quick", ...)` (sizes chosen so the whole quick suite takes about 10 minutes on this machine; Task 10 measures it); `smoke_params` with the smallest size and `repeats=1, warmup=0`. `notes` carries the limit text the README states for that number. Model loading and capture code go to `benchmarks/harness/models.py` and `derived.py` builders.
- [ ] **Step 2:** Add catalogue entries for every input the ported code reads; `run.py data` regenerates `DATA.md`.
- [ ] **Step 3:** `python benchmarks/run.py run <suite>.* --smoke --device cuda:0` on this machine: every benchmark runs, every check is `equal` or `ambiguous:<n>` as the old script reported, exit 0.
- [ ] **Step 4:** Comparison: for at least one benchmark per suite file, preferably one that backs a headline number, run `full` and record in `benchmarks/CLAIMS.md` the old ratio, the new ratio and the environment difference. Within 25% counts as consistent; a larger gap is investigated until explained by the environment or fixed as a port error.
- [ ] **Step 5:** `pytest tests/python/test_bench_harness.py -q` and the goldens that import `benchmarks.harness` still pass; commit `bench: port <suites>`.

### Task 5: `merge` and `tiling` suites

**Files:** Create `benchmarks/suites/merge.py`, `benchmarks/suites/tiling.py`, `benchmarks/harness/models.py`. Sources: `bench_postprocess.py` (levels 1–2, all `--methods`, synthetic and real sets), `bench_grid.py` only if Task 1 assigned a claim to it, `bench_end_to_end.py` and `array_native_sliced.py` (level 3 SAHI variants: numba baseline, drop-in, array-native, auto; imgsz 640 batch 8 conf 0.1 and imgsz 1280 batch 1 conf 0.25; densest, 1920×1080, median images and the 2×2 mosaic), `bench_supervision.py` (with `--with-fastpipo`), `bench_tiling.py`, `capture_raw.py` and `make_mosaic.py` (as derived builders).

### Task 6: `obb` and `fusion` suites

**Files:** Create `benchmarks/suites/obb.py`, `benchmarks/suites/fusion.py`. Sources: `bench_obb.py` (three levels, DOTA8, mosaics, densest DOTA-v1.0 val by raw box count as a derived selection), `bench_v0_4.py`, `bench_v0_5.py`, `bench_v0_6.py` (3D: MONAI bundle on LUNA16 fold 0 with flip TTA, bundle and dense settings; 1D: ActionFormer on THUMOS14). Move the function `test_v010_api.py` checks out of `bench_obb.py` into `benchmarks/suites/obb.py` and point the test at it.

### Task 7: `preprocess` and `masks` suites

**Files:** Create `benchmarks/suites/preprocess.py`, `benchmarks/suites/masks.py`. Sources: `bench_preprocess.py` (kernel and full), `bench_masks.py` (parts kernel, full, scale, e2e, iou, modes, window; only the configurations Task 1 assigned).

### Task 8: `decode`, `keypoints` and `top_down` suites

**Files:** Create `benchmarks/suites/decode.py`, `benchmarks/suites/keypoints.py`, `benchmarks/suites/top_down.py`. Sources: `bench_decode.py`, `bench_keypoints.py` (including the seam count if Task 1 assigned it), `bench_top_down.py`. The rtmlib and mmpose reference modules load from the pinned wheels as the goldens do (`FASTPIPO_RTMLIB_WHEEL`, `FASTPIPO_MMPOSE_WHEEL`); the wheels become catalogue entries of kind `code` with their sha256 from `requirements-rtmlib.txt` / `requirements-mmpose.txt`.

### Task 9: `ultralytics` suite

**Files:** Create `benchmarks/suites/ultralytics.py`. Sources: `bench_ultralytics_tiles.py` (parts kernel, merge, e2e, mosaic at conf 0.1, GPU and CPU), using `benchmarks.harness.ultralytics_shim` and `ultralytics_payloads`.

### Task 10: Page builder, quick suite timing, CI, removals

**Files:**
- Create: `benchmarks/harness/page.py`; `tools/check_dist.py`, `tools/bench_simd.py` (`git mv`); `tests/python/reference/__init__.py`, `test_v0_4_reference.py`, `test_v0_5_reference.py`, `test_v0_6_reference.py`
- Delete: `benchmarks/python/` (all of it), `benchmarks/results/*/` (the 21 old directories), `benchmarks/CLAIMS.md` after its content is in Task 11's README
- Modify: `benchmarks/run.py` (`page`), `benchmarks/results/README.md` (generated), `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `.gitignore` (run directories), `pyproject.toml` (`sdist.exclude` keeps excluding `benchmarks/results`; add nothing else), `requirements-bench.txt` (torch 2.11.0, torchvision 0.26.0, plain pins; rtmlib/mmpose stay wheel downloads)

**Interfaces:**
- Produces: `render_page(run_dirs: list[Path]) -> str`; `run.py page [RUN_DIR...] [--out PATH] [--check]`. The page: a header naming each run's machine (CPU, GPU, OS), FastPiPo version and git commit, mode, and the sentence that the numbers come from one machine and are not final; then per suite and level a table `benchmark | case | FastPiPo median (p95) | reference median (p95) | ratio of medians | check`, the benchmark's `notes` under its table, and a link to `DATA.md` for inputs. Smoke runs render with "smoke run: not a measurement" in place of ratios. With no run directories, the page lists the registered benchmarks, their needs and the command to run them.
- The reference probe tests carry over every probe CI runs today (`v0_4_step0.py --probe exp --probe sum_order --probe nep50`, `v0_5_step0.py --probe vectorize --probe sum8 --probe axis0 --probe floor_mod --probe sv_operands`, `v0_6_step0.py`), one test per probe, same assertions; they skip with `importorskip` like the goldens (and fail under `FASTPIPO_REQUIRE_REFERENCES`).

- [ ] **Step 1: Failing tests:** `test_page_smoke_run_has_no_ratios`, `test_page_header_names_machine`, `test_page_without_runs_lists_benchmarks` (in `test_bench_harness.py`); the three reference test files (run them against the old probe scripts' output first to confirm the same verdicts).
- [ ] **Step 2:** FAIL. **Step 3:** Implement `page`; port the probes; `git mv` the two tools and update their paths in `ci.yml` (lines 212, 244, 366 today) and `release.yml` (line 77).
- [ ] **Step 4:** CI changes in `ci.yml`: replace the three probe steps in `test`, `test-arm` and `test-platform` with nothing (the probes now run inside `pytest tests/python`); in the `test` job, Python 3.12 / NumPy 2.x leg only, add a step `pip install -r benchmarks/requirements-quick.txt` and `python benchmarks/run.py run --suite quick --smoke --out "$RUNNER_TEMP/bench"` then `python benchmarks/run.py page "$RUNNER_TEMP/bench" --out "$RUNNER_TEMP/page.md"`; in `lint`, add `python benchmarks/run.py data --check`.
- [ ] **Step 5:** Quick suite timing: `python benchmarks/run.py run --suite quick` on this machine; record wall time in `CLAIMS.md`; adjust `quick_params` until it is about 10 minutes (±50%).
- [ ] **Step 6:** Delete `benchmarks/python/` and the old `benchmarks/results/*/` directories (only after every Tasks 5–9 comparison is recorded). `git grep -n "benchmarks/python\|benchmarks/datasets"` outside `docs/decisions.md`, `.kiro/specs/` and `CHANGELOG.md` history entries returns nothing.
- [ ] **Step 7:** `pytest tests/python -q` (spike env), `/tmp/ml_tests.sh tests/python/golden -q`, `python benchmarks/run.py data --check`, `python benchmarks/run.py page --check`; commit `bench: page builder, CI smoke run, reference probes as tests; remove the old scripts and results`.

### Task 11: Documentation, steering, version

**Files:**
- Create: `benchmarks/README.md`
- Modify: `README.md` ("Performance" section and the top bullets: a note that the numbers were measured before v0.17 with the old scripts, available at commit `4feadc5`, and are re-measured in v0.19; old `benchmarks/results/...` links point to that commit's tree on GitHub), `CONTRIBUTING.md` (benchmarks: link to `benchmarks/README.md`; replace "Performance claims need numbers from `benchmarks/python`"), `docs/decisions.md` (two rows: roadmap "v0.17 benchmark suite, v0.18 reference versions, v0.19 documentation and the full measurement; 0.3.0 and later released after v0.19", supersedes the version numbers of the 8 Dec 2026 row "Top-down pose split"; and "benchmark suite rebuilt; old results and scripts removed, recoverable at `4feadc5`" with the calls of design "Calls made by the agent"), `CHANGELOG.md` (`## 0.17.0 - unreleased`), `.kiro/steering/product.md` (roadmap line, result-path references note), `.kiro/steering/structure.md` (new `benchmarks/` and `tools/` tree, `tests/python/reference/`, the import rule), `.kiro/steering/tech.md` (benchmark baseline rules point to `benchmarks/run.py`; requirements files), version 0.17.0 in `CMakeLists.txt`, `pyproject.toml`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp`, `tests/python/test_greedy_nmm_validation.py`, `tests/cmake/consumer/CMakeLists.txt`
- `benchmarks/README.md` sections: install (`requirements-quick.txt` for quick, `requirements-bench.txt` plus the PyTorch CUDA index URL for full), `list` / `fetch` / `run` / `page` / `data` with examples, where inputs go (`FASTPIPO_BENCH_DATA`), what needs a GPU and what a contributor without one can reproduce, how to add a benchmark (a 15-line example with `@benchmark`, `Case`, `check`), the claim inventory table from `CLAIMS.md` (claim, where it is stated, benchmark name), and the port comparison table.

- [ ] **Step 1:** Write the documents and bump the version.
- [ ] **Step 2:** Rebuild (`python -m pip install -e . --no-build-isolation -q`); `pytest tests/python/test_greedy_nmm_validation.py tests/python/test_typing.py -q`; `bash tests/cmake/run_consumer.sh /tmp/prefix-017`; `python -m mypy`; `python tools/check_dist.py` on a freshly built wheel and sdist (`python -m build` with `PIP_CONSTRAINT=requirements-build.txt`).
- [ ] **Step 3:** Commit `docs: v0.17 benchmark suite documents and version 0.17.0`.

### Task 12: Final verification

- [ ] **Step 1:** `/tmp/run_full.sh` (spike env and NumPy 1.26 env, background): pass counts equal Task 2's baseline plus the new harness and reference tests, zero failures.
- [ ] **Step 2:** `/tmp/ml_tests.sh tests/python -q`: zero failures.
- [ ] **Step 3:** C++: `cmake --build build/cpp -j8 && ./build/cpp/tests/cpp/fastpipo_tests` (197 cases, unchanged).
- [ ] **Step 4:** `python benchmarks/run.py run --suite full --smoke --device cuda:0` on this machine: every registered benchmark runs (none skipped for missing inputs), exit 0; `python benchmarks/run.py page <that dir> --out /tmp/page.md` renders.
- [ ] **Step 5:** Fresh-clone check: `git clone . /tmp/fpp-clone && cd /tmp/fpp-clone`, new venv, `pip install . -r benchmarks/requirements-quick.txt`, `python benchmarks/run.py run --suite quick --smoke`: exit 0 with `FASTPIPO_BENCH_DATA` pointing at an empty temp directory.
- [ ] **Step 6:** `git status` clean; no file under `benchmarks/` larger than 1 MB; `git grep -nE "/home/|jupyter-"` returns nothing new.
