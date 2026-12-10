# v0.19 Documentation and Full Measurement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generated Markdown API reference, a mkdocs-material site rendered from the same files, nine CPU notebooks by task, a README front page with guides, and one committed full benchmark run whose numbers replace every current claim, as version 0.19.0 (unreleased).

**Architecture:** One source per text: `tools/gen_api.py` turns `__all__` and docstrings into `docs/api/*.md`; a mkdocs hook (`tools/mkdocs_hooks.py`) places root files on the site and rewrites only link targets; notebooks fetch every input through one pinned, checksummed helper and run in their own workflow. The harness records load and GPU use per benchmark and can update single benchmarks of a run directory, so the committed run `benchmarks/results/v0.19/` stays one directory.

**Tech Stack:** Python 3.12 tools, mkdocs + mkdocs-material + mkdocs-jupyter, nbformat + nbclient, onnxruntime, GitHub Actions and Pages.

**Spec:** `.kiro/specs/v0.19-documentation/design.md` (section names below refer to it).

## Global Constraints

- No library feature or API change (non-goals); a wrong docstring is fixed in the task that finds it.
- English only. `docs/decisions.md` append-only. Never push, tag or release. No `secret/`, home paths, weights, datasets, input image files or `semantic-review/` in commits. Commit with `GIT_AUTHOR_NAME="Panyapat Wongdee" GIT_AUTHOR_EMAIL="panyapat_wongdee@hotmail.com"` and the same `GIT_COMMITTER_*`.
- Notebooks never use DOTA or VisDrone; their images are CC-BY or CC0 with the credit in the notebook; AGPL-3.0 weights are downloaded at run time with a sentence saying so, never committed.
- Notebook pins = golden pins: torch 2.15.0+cpu, torchvision 0.29.2+cpu, ultralytics 8.4.231, transformers 5.27.0, sahi 0.14.2, supervision 0.33.1, ensemble-boxes 1.0.11; plus onnxruntime; rtmlib is not installed.
- Benchmark pins stay those of `requirements-bench.txt` (torch 2.11.0+cu126, torchvision 0.26.0).
- Publishing thresholds: 1-minute load average ≤ 4 at the start and the end of a benchmark; no other process on the GPU the benchmark used.
- The full run happens after every code change (Task 10 is the last code task); after Task 11 only documents change. Stop after Task 11 and report to the developer before Task 12.
- Every new or moved Markdown file builds under `mkdocs build --strict`.
- Environments: notebooks and docs tools in `/tmp/upvenv` (golden pins, CPU torch 2.15); benchmarks in `~/miniforge3/envs/fastpipo-spike` (`export PATH=~/miniforge3/envs/fastpipo-spike/bin:$PATH`); unit tests with `/tmp/gt.sh up <args>`.

## Review Focus

- A public name added to an `__all__` without a topic in `gen_api.TOPICS`: the script fails and names it (Task 2: `test_untopiced_name_fails`).
- A signature default whose repr holds a memory address or a path (`<object at 0x...>`, `/home/...`): the page shows a stable text, so `--check` does not flap between runs (Task 2: `test_render_is_stable`).
- A README link to a file the site does not hold (`LICENSE`, `tests/...`): the site links to GitHub at the release tag instead of failing `--strict` (Task 3: `test_site_link_outside_site`).
- A partial download or a changed upstream file: the asset helper raises, names the asset and leaves no file in the cache (Task 5: `test_fetch_bad_checksum_leaves_nothing`).
- A rerun into the committed run directory: the old JSON of that benchmark is replaced, the others stay, `run.json` lists the update with its commit, and a rerun from a dirty tree or another commit is refused unless `--allow-other-commit` (Task 1: `test_update_replaces_one_benchmark`, `test_update_refuses_other_commit`).

---

### Task 1: Harness: load and GPU conditions per benchmark, updating a run directory

**Files:**
- Modify: `benchmarks/harness/report.py`, `benchmarks/harness/runner.py`, `benchmarks/harness/page.py`, `benchmarks/run.py`, `benchmarks/README.md` (Results section)
- Test: `tests/python/test_bench_runner.py`, `tests/python/test_bench_page.py`

**Interfaces:**
- Produces (`report.py`): `conditions() -> dict` with keys `"time"` (float), `"loadavg"` (3-tuple or `None`), `"gpus"` (list of `{"index": int, "utilization": int, "other_processes": [{"pid": int, "used_memory_mib": int}]}`, or `None` without `nvidia-smi`); the current process is excluded from `other_processes`. Reads `nvidia-smi --query-gpu=index,uuid,utilization.gpu --format=csv,noheader,nounits` and `--query-compute-apps=gpu_uuid,pid,used_memory`.
- Produces (`runner.py`): `QUIET_LOADAVG = 4.0`; `busy(start: dict, end: dict, device: str) -> list[str]` (human-readable reasons, empty when quiet; the GPU checked is the index of `device` after `CUDA_VISIBLE_DEVICES` mapping; a CPU device checks load only); each benchmark JSON gains `"conditions": {"start": ..., "end": ..., "busy": [...]}`; `run_benchmarks(..., update: bool = False, allow_other_commit: bool = False)`.
- Produces (`run.py`): `run --update` (existing `--out` with a `run.json` allowed; the selected benchmarks' JSON files are replaced; `run.json` entries of the same name are replaced and `"updates": [{"names": [...], "started", "finished", "git_commit", "git_dirty", "loadavg_end"}]` appended) and `--allow-other-commit`.
- Produces (`page.py`): under each benchmark heading a line `Load average a → b; GPU n: alone` (or the reasons of `busy`), and a bold warning line when `busy` is non-empty; the run header lists updates with their time and commit.

- [ ] **Step 1: Failing tests.** `test_bench_runner.py`: `test_conditions_shape` (monkeypatch `subprocess.run` with canned nvidia-smi CSV of two GPUs and one foreign pid on GPU 1, and `os.getpid` to a pid also listed: own pid excluded, foreign one kept); `test_conditions_without_nvidia_smi` (`FileNotFoundError` → `"gpus": None`); `test_busy_thresholds` (load 4.0 quiet, 4.01 busy; foreign process on the used GPU busy, on the other GPU quiet; `CUDA_VISIBLE_DEVICES="1"` with `cuda:0` checks GPU 1); `test_update_replaces_one_benchmark` (run two registered toy benchmarks into a tmp dir, rerun one with `update=True`: its JSON mtime changes, the other's does not, `run.json["updates"]` has one entry naming it); `test_update_refuses_other_commit` (monkeypatch `report._git` so the commit differs from `run.json`'s or `git_dirty` is true: `SystemExit` unless `allow_other_commit=True`); `test_run_refuses_existing_dir_without_update` (unchanged behavior). `test_bench_page.py`: `test_page_shows_conditions_and_busy_warning`, `test_page_lists_updates`.
- [ ] **Step 2:** `/tmp/gt.sh up tests/python/test_bench_runner.py tests/python/test_bench_page.py -q`: the new tests fail.
- [ ] **Step 3:** Implement the interfaces above. The committed `benchmarks/results/README.md` (no run) does not change; check with `python benchmarks/run.py page --check`.
- [ ] **Step 4:** Tests of Step 2 pass; `python benchmarks/run.py run --suite quick --smoke --out /tmp/smk && python benchmarks/run.py page /tmp/smk --out /tmp/smk.md` shows the conditions line; `python benchmarks/run.py run merge.nms_kernel.synthetic --smoke --out /tmp/smk --update` passes.
- [ ] **Step 5:** Commit `bench: record load and GPU use per benchmark; run --update replaces benchmarks of a run directory`.

### Task 2: Generated API reference

**Files:**
- Create: `tools/gen_api.py`, `docs/api/index.md` and one page per topic (generated), `tests/python/test_gen_api.py`
- Modify: `.github/workflows/ci.yml` (`test` job, the `python == '3.12' && numpy == '<2.6'` leg: `python tools/gen_api.py --check`), docstrings that render wrongly
- Modify: `tools/check_dist.py` only if it lists `tools/` contents

**Interfaces:**
- Produces: `TOPICS: dict[str, tuple[str, tuple[str, ...]]]` (page file name → (title, qualified names such as `"fastpipo.greedy_nmm"`, `"fastpipo.sahi.register"`)); pages `merge.md` (nms, nmm, greedy_nmm, soft_nms, weighted_boxes_fusion, non_maximum_weighted, box_iou, mask_iou, Groups, MergeResult, SoftNmsResult, FusionResult), `tiling.md`, `preprocess.md`, `masks.md` (incl. classify), `decode.md`, `keypoints.md`, `top_down.md`, `sahi.md`, `supervision.md`, `ensemble_boxes.md`; `render() -> dict[str, str]` (file name → text); `main(argv: list[str] | None = None) -> int` with `--check` (exit 1 and the file names when out of date) and `--out` (default `docs/api`).
- Sources: `fastpipo.__all__` minus `__version__` and the three module names, plus the `__all__` of `fastpipo.sahi`, `fastpipo.supervision`, `fastpipo.ensemble_boxes`; `inspect.signature`, `inspect.getdoc`; dataclasses list `dataclasses.fields` with types; classes list public methods that have a docstring.
- Each page: a first line `<!-- generated by tools/gen_api.py; edit the docstrings, then run python tools/gen_api.py -->`, a `#` title, then per name `## fpp.name` (`fastpipo.sahi.name` etc.), the signature in a ```` ```python ```` block, the docstring with ``` ``x`` ``` → `` `x` ``. `index.md` lists every page and name.

- [ ] **Step 1: Failing tests** (`test_gen_api.py`, imports the script with `importlib` from `tools/`): `test_every_public_name_has_one_topic` (the set of qualified names in `TOPICS` equals the four `__all__` sources, no duplicates); `test_untopiced_name_fails` (monkeypatch `fastpipo.__all__` with an extra existing name not in TOPICS: `render()` raises `ValueError` whose message contains it); `test_render_is_stable` (two `render()` calls are equal; no text matches `r" at 0x[0-9a-f]+"`, `"/home/"`, `"\\Users\\"`); `test_double_backticks_become_code` (`fpp.greedy_nmm`'s section contains `` `(N, 4)` `` and no ``` `` ```); `test_dataclass_fields_listed` (`MergeResult` section names `boxes`, `scores`, `class_ids`); `test_check_detects_stale` (write to a tmp `--out`, edit one file, `main(["--check", "--out", tmp])` returns 1).
- [ ] **Step 2:** `/tmp/gt.sh up tests/python/test_gen_api.py -q`: fails (no script).
- [ ] **Step 3:** Implement; run `python tools/gen_api.py`; read every page and fix docstrings that render unreadably (reST roles, tables); rerun.
- [ ] **Step 4:** Tests pass; `python tools/gen_api.py --check` exits 0; `tests/python/test_typing.py` and `python -m mypy` clean.
- [ ] **Step 5:** Commit `docs: API reference generated from the docstrings (tools/gen_api.py, docs/api/)`.

### Task 3: Website (mkdocs-material) built in CI, published on a release tag

**Files:**
- Create: `mkdocs.yml`, `requirements-docs.txt`, `tools/mkdocs_hooks.py`, `tests/python/test_docs_hook.py`
- Modify: `.github/workflows/ci.yml` (new job `docs`), `.github/workflows/release.yml` (new job `docs` after `publish-pypi`), `.github/dependabot.yml` (pip entry for `requirements-docs.txt`), `.gitignore` (`site/`)

**Interfaces:**
- Produces (`tools/mkdocs_hooks.py`): `ROOT_FILES: dict[str, str]` (repo path → site path): `README.md → index.md`, `CHANGELOG.md → changelog.md`, `CONTRIBUTING.md → contributing.md`, `benchmarks/README.md → benchmarks/suite.md`, `benchmarks/DATA.md → benchmarks/data.md`; `site_link(page_repo_path: str, target: str, version: str) -> str` (pure: external URLs and `#anchors` unchanged; a target that resolves to `docs/x` becomes the relative site path of `x`; to a `ROOT_FILES` key, its site path; anything else `https://github.com/panyapat-wongdee/fastpipo/blob/v{version}/{path}`); mkdocs hooks `on_files` (adds the root files with `File.generated`, content unchanged) and `on_page_markdown` (rewrites Markdown link targets only, through `site_link`). `version` is `fastpipo`'s from `pyproject.toml` (read as text, no import).
- `mkdocs.yml`: `docs_dir: docs`, `hooks: [tools/mkdocs_hooks.py]`, theme material with search, `mkdocs-jupyter` with `execute: false`, `exclude_docs` for `superpowers/` if present; nav Home, Guides (`guide/`), Examples (`examples/*.ipynb`), API reference (`api/`), Benchmarks (`benchmarks.md`, `benchmarks/suite.md`, `benchmarks/data.md`), Semantics, Architecture, Decisions, Changelog, Contributing. Pages added by later tasks are added to the nav by those tasks.
- `requirements-docs.txt`: exact `==` pins of mkdocs, mkdocs-material, mkdocs-jupyter (newest releases at the time, `pip index versions`).
- CI job `docs` (ubuntu-24.04, Python 3.12, no FastPiPo build): `pip install -r requirements-docs.txt && mkdocs build --strict`. Release job `docs`: `needs: [publish-pypi]`, `if: github.event_name == 'push'`, `permissions: {pages: write, id-token: write}`, `environment: github-pages`, build with `--strict`, then `actions/upload-pages-artifact` (path `site`) and `actions/deploy-pages` (current majors, pinned like the other actions in the file).

- [ ] **Step 1: Failing tests** (`test_docs_hook.py`, no mkdocs needed: import only `site_link` and `ROOT_FILES`): `test_site_link_docs_target` (`site_link("README.md", "docs/semantics.md#ties", "0.19.0") == "semantics.md#ties"`; from `docs/guide/tiling.md`, `"../semantics.md"` → `"../semantics.md"`); `test_site_link_root_file` (from `docs/guide/x.md`, `"../../CHANGELOG.md"` → `"../changelog.md"`; from `README.md`, `"benchmarks/README.md"` → `"benchmarks/suite.md"`); `test_site_link_outside_site` (from `README.md`, `"LICENSE"` → `"https://github.com/panyapat-wongdee/fastpipo/blob/v0.19.0/LICENSE"`; `"tests/python/golden/"` likewise); `test_site_link_external_unchanged` (`https://`, `mailto:`, `#x`).
- [ ] **Step 2:** Run: fails (no module).
- [ ] **Step 3:** Implement the hook, `mkdocs.yml`, requirements, the CI and release jobs.
- [ ] **Step 4:** Tests pass; `pip install -r requirements-docs.txt` into `/tmp/docsvenv` and `mkdocs build --strict` succeeds; open `site/index.html` links to semantics, changelog and LICENSE resolve; `python -c "import yaml,sys; [yaml.safe_load(open(f)) for f in sys.argv[1:]]" .github/workflows/*.yml` parses.
- [ ] **Step 5:** Commit `docs: mkdocs-material site from the repository Markdown (strict build in CI, Pages deploy on release)`.

### Task 4: Guides and the README front page

**Files:**
- Create: `docs/guide/index.md`, `tiling.md`, `oriented.md`, `fusion.md`, `preprocessing.md`, `masks.md`, `decoding.md`, `keypoints.md`, `top-down-pose.md`, `ultralytics-tiling.md`, `cpp.md`, `input-rules.md`
- Modify: `README.md`, `mkdocs.yml` (nav), links in `docs/*.md`, `CONTRIBUTING.md`, `benchmarks/README.md` that pointed into moved README sections

**Interfaces:**
- Consumes: Task 3's strict build as the link check.
- Produces: README sections exactly as the design sketch (one paragraph, Install, What it does, Performance, Correctness, C++ library, Contributing, Citing, License). "What it does" is a table `Task | Example | Guide | Notebook` with one row per guide; the Notebook column stays empty in this task; each notebook task fills its rows with `docs/examples/<name>.ipynb`, so every link is live when it is added. The Performance section keeps today's text unchanged until Task 12; the Semantics, Input rules, API conventions, Testing and Roadmap sections move to `docs/guide/` or `docs/semantics.md` without rewording.

- [ ] **Step 1:** Move each README section (`## Ways to use it` subsections, Preprocessing, Classification and masks, Decoding, Keypoints and pose, Top-down pose and RTMO, Ultralytics tiling, Using the C++ library, Input rules, API conventions) into its guide verbatim, fixing only relative links and headings; each guide ends with "API reference" links to its `docs/api/` page.
- [ ] **Step 2:** Rewrite the README as the front page (about 150 lines without the unchanged Performance section). Every code example in the README still runs: extract the README's ```` ```python ```` blocks that do not need a model into `/tmp/readme_check.py` and run them in `/tmp/upvenv`.
- [ ] **Step 3:** `mkdocs build --strict` succeeds; `git grep -n "README.md#" -- docs benchmarks CONTRIBUTING.md` lists no anchor that no longer exists.
- [ ] **Step 4:** Commit `docs: README as a front page; feature detail moved to docs/guide/ by task`.

### Task 5: Notebook infrastructure

**Files:**
- Create: `docs/examples/requirements.txt`, `docs/examples/_assets.py`, `tools/run_notebooks.py`, `.github/workflows/notebooks.yml`, `tests/python/test_example_assets.py`, `tests/python/test_notebooks_static.py`
- Modify: `.gitignore` (`.fastpipo-examples-cache/` if used locally), `.github/dependabot.yml`

**Interfaces:**
- Produces (`docs/examples/_assets.py`, stdlib only): `ASSETS: dict[str, Asset]`, `Asset = NamedTuple(url: str, sha256: str, filename: str, license: str, credit: str, note: str)`; `cache_dir() -> Path` (`FASTPIPO_EXAMPLES_CACHE`, default `~/.cache/fastpipo-examples`, `%LOCALAPPDATA%\fastpipo-examples` on Windows); `fetch(name: str) -> Path` (cached file whose sha256 matches, else download to a temp file in the cache dir, verify, `os.replace`; on mismatch delete the temp file and raise `RuntimeError` naming the asset, the expected and the actual hash); `credit(name: str) -> str` (license and credit line for the notebook to print). Notebooks import it with `sys.path.insert(0, str(Path.cwd()))` from `docs/examples/`.
- Produces (`tools/run_notebooks.py`): `main(argv)`: `run_notebooks.py [--write] [--timeout 900] [names...]` executes each notebook of `docs/examples/*.ipynb` with nbclient in `docs/examples/` (kernel `python3`); without `--write` the executed copy is discarded; with `--write` outputs are saved in place with execution counts; exits 1 on any cell error, printing the notebook and cell.
- Produces (`test_notebooks_static.py`, no execution, runs in every CI test job): `NOTEBOOKS` = the nine names of the design table; for each existing notebook: valid nbformat 4; first cell is Markdown containing `"Runs in about"` and a `"Task:"` line; every code cell has an `execution_count` and no `"output_type": "error"`; file ≤ 1.5 MB; no `"/home/"`, `"\\Users\\"` or `"/tmp/"` in any output; every image asset it fetches is credited (`_assets.credit(` appears in the notebook text for each `fetch("` name whose `ASSETS[...].license` is not empty). Missing notebooks are skipped until Task 9, where the test requires all nine.
- Workflow `notebooks.yml`: `on: push` and `pull_request` with `paths: [python/**, src/**, include/**, docs/examples/**, tools/run_notebooks.py, .github/workflows/notebooks.yml]`, `schedule` weekly, `workflow_dispatch`; ubuntu-24.04, Python 3.12; build FastPiPo (as the `test` job); `pip install -r docs/examples/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu`; `actions/cache` on the examples cache, `~/.cache/huggingface` and `~/.cache/torch`, keyed by `hashFiles('docs/examples/_assets.py', 'docs/examples/requirements.txt')`; `python tools/run_notebooks.py`.

- [ ] **Step 1: Failing tests** (`test_example_assets.py`, no network; uses a local `file://` URL in a monkeypatched `ASSETS`): `test_fetch_downloads_and_verifies`; `test_fetch_uses_cache` (second call does not open the URL: monkeypatch `urllib.request.urlopen` to raise); `test_fetch_bad_checksum_leaves_nothing` (`RuntimeError` naming the asset; the cache dir holds no file of that name and no temp file); `test_assets_table_complete` (every real entry: `https://` or `http://images.cocodataset.org/` URL, 64 lowercase hex sha256, non-empty `license` and `credit` for images and weights). `test_notebooks_static.py` as above (passes vacuously now).
- [ ] **Step 2:** Run: the asset tests fail.
- [ ] **Step 3:** Implement `_assets.py` (empty `ASSETS` plus entries added by the notebook tasks), `run_notebooks.py`, the requirements (exact pins of the golden versions, onnxruntime, nbclient, ipykernel, matplotlib, pillow) and the workflow.
- [ ] **Step 4:** Tests pass; `pip install -r docs/examples/requirements.txt` into `/tmp/upvenv` resolves without changing the golden pins (`pip check` clean).
- [ ] **Step 5:** Commit `docs: notebook infrastructure (pinned assets, runner, CI workflow, static checks)`.

### Task 6: Notebooks 1 and 5 (getting started, preprocessing)

**Files:**
- Create: `docs/examples/getting-started.ipynb`, `docs/examples/preprocessing.ipynb`
- Modify: `docs/examples/_assets.py` (one COCO or Commons image, CC-BY or CC0, license checked on its source page), `mkdocs.yml` (nav), `docs/guide/preprocessing.md` (link), `README.md` (Notebook column of the rows of these notebooks; Tasks 7-9 do the same for theirs)

**Interfaces:**
- Consumes: `_assets.fetch`, `_assets.credit`, `tools/run_notebooks.py`.

- [ ] **Step 1:** `getting-started`: synthetic boxes from a fixed seed; `fpp.nms`, `greedy_nmm`, `soft_nms`, `weighted_boxes_fusion`, `box_iou`, `tile_grid` + `merge_tiles` on per-tile boxes; prints each result's fields and shapes; ends with a map of the other notebooks by task. No reference check (the cell says the goldens under `tests/python/golden/` cover each function).
- [ ] **Step 2:** `preprocessing`: the image through `fpp.Preprocessor` with `Letterbox` (YOLO input) and with `Resize` + `Normalize` ImageNet preset; compare with torchvision `transforms.v2` (Resize antialias=False + Normalize) and report the max absolute difference with the bound the guide states; box mapping back with `ImageMeta`; figure of the letterboxed input.
- [ ] **Step 3:** `python tools/run_notebooks.py --write getting-started preprocessing` in `/tmp/upvenv` (examples requirements installed); `test_notebooks_static.py` passes; `mkdocs build --strict` passes.
- [ ] **Step 4:** Commit `docs: getting-started and preprocessing notebooks`.

### Task 7: Notebooks 2, 3 and 9 (tiled detection, oriented boxes, Ultralytics tiling)

**Files:**
- Create: `docs/examples/tiled-detection.ipynb`, `oriented-boxes.ipynb`, `ultralytics-tiling.ipynb`
- Modify: `_assets.py` (`yolo26n.pt`, `yolo26n-obb.pt` from the Ultralytics assets release with sha256 and the AGPL-3.0 note; a crowded CC-BY/CC0 street or crowd image; a CC-BY/CC0 aerial image with ships, vehicles or planes), `mkdocs.yml`, the three guides (links)

**Interfaces:**
- Consumes: Task 5; for the reference calls, read `tests/python/golden/` tests of `merge_tiles`, `tile_grid(semantics="ultralytics")` and the supervision OBB adapter for the exact reference functions and arguments.

- [ ] **Step 1:** `tiled-detection`: (a) own runtime: `fpp.tile_grid`, `fpp.crop_tiles`, `yolo26n` on each crop, `fpp.merge_tiles(method="greedy_nmm")`; (b) SAHI: `get_sliced_prediction` with SAHI's Ultralytics model, then the same with `fastpipo.sahi.register()`, assert identical predictions; (c) supervision: `InferenceSlicer(overlap_filter=NONE)` + `fastpipo.supervision.with_nmm` against the slicer's own NMM filter, assert equal; one figure.
- [ ] **Step 2:** `oriented-boxes`: `yolo26n-obb` on the aerial image (tiles if large); `fpp.nms` / `greedy_nmm` / `soft_nms` on corners against `sv.Detections.with_nms` / `with_nmm` / `with_soft_nms` on oriented boxes (equal); if the model finds fewer than 10 boxes the notebook uses synthetic corners from a fixed seed (no import from `benchmarks/`) and says so (decide once while writing; the committed notebook has one path).
- [ ] **Step 3:** `ultralytics-tiling`: `tile_grid(semantics="ultralytics")` and `merge_tiles(semantics="ultralytics")` against the reference path the goldens use, with a note that Ultralytics is needed only for the comparison cell.
- [ ] **Step 4:** `python tools/run_notebooks.py --write tiled-detection oriented-boxes ultralytics-tiling`; static test; strict build.
- [ ] **Step 5:** Commit `docs: tiling, oriented-box and Ultralytics tiling notebooks`.

### Task 8: Notebooks 4, 6 and 7 (fusion and TTA, decoding, classification and masks)

**Files:**
- Create: `docs/examples/fusion-and-tta.ipynb`, `decoding.ipynb`, `classification-and-masks.ipynb`
- Modify: `_assets.py` (`yolo26n-seg.pt`; torchvision and transformers weights are fetched by their libraries into the cached `~/.cache/torch` and `~/.cache/huggingface`, revision pinned for `facebook/detr-resnet-50`), `mkdocs.yml`, guides (links)

**Interfaces:**
- Consumes: Task 5; reference calls as in `tests/python/golden/` (ensemble-boxes, transformers DETR, torchvision decoders, Ultralytics seg, torch interpolate).

- [ ] **Step 1:** `fusion-and-tta`: `yolo26n` on the image, its horizontal flip and a 1.25× resize; `fpp.weighted_boxes_fusion(semantics="ensemble_boxes")` and `fastpipo.ensemble_boxes.weighted_boxes_fusion` against `ensemble_boxes` (bit-equal); `soft_nms`; 1D and 3D fusion on synthetic segments and boxes against `ensemble_boxes` (bit-equal).
- [ ] **Step 2:** `decoding`: raw outputs of `yolo26n` (the tensor the exported model emits) → `fpp.decode_yolo` against Ultralytics' results; DETR logits and boxes → `fpp.decode_detr` against `post_process_object_detection`; `fasterrcnn_mobilenet_v3_large_320_fpn` head outputs → `fpp.decode_faster_rcnn` against torchvision's detections (equal within the criteria of `docs/semantics.md`).
- [ ] **Step 3:** `classification-and-masks`: `mobilenet_v3_small` logits → `fpp.classify` against softmax top-k; `lraspp_mobilenet_v3_large` logits → `fpp.semantic_masks` against `F.interpolate` + `argmax` (torch 2.15: bit-equal); `yolo26n-seg` prototypes → `fpp.masks_from_prototypes` against Ultralytics' masks; mask NMS against supervision.
- [ ] **Step 4:** `python tools/run_notebooks.py --write fusion-and-tta decoding classification-and-masks`; static test; strict build.
- [ ] **Step 5:** Commit `docs: fusion, decoding and classification/mask notebooks`.

### Task 9: Notebook 8 (keypoints and pose), all nine required

**Files:**
- Create: `docs/examples/keypoints-and-pose.ipynb`
- Modify: `_assets.py` (`yolo26n-pose.pt`; the RTMPose-t ONNX archive rtmlib 0.0.16 downloads, URL and sha256 read from the rtmlib wheel's source, Apache-2.0), `tests/python/test_notebooks_static.py` (all nine must exist), `README.md` "What it does" (every notebook link live), `mkdocs.yml`, guides (links)

- [ ] **Step 1:** `keypoints-and-pose`: `yolo26n-pose` raw output → `fpp.decode_yolo(keypoint_shape=...)` against Ultralytics' keypoints; `fpp.oks_nms` and `soft_oks_nms` on the decoded rows; `fastpipo.supervision.key_points_with_oks_nms` on `sv.KeyPoints`; top-down: persons from `yolo26n`, `fpp.top_down_crop`, RTMPose-t with onnxruntime, `fpp.decode_simcc`, keypoints back on the image; a Markdown cell names `tests/python/golden/` files that check SimCC and OKS against rtmlib 0.0.16 and mmpose 1.3.2.
- [ ] **Step 2:** `python tools/run_notebooks.py --write keypoints-and-pose`, then `python tools/run_notebooks.py` (all nine, without writing) passes; static test requires nine and passes; strict build.
- [ ] **Step 3:** Commit `docs: keypoints and pose notebook; every task in the README links its notebook`.

### Task 10: Version 0.19.0, decisions, steering (last code change before the run)

**Files:**
- Modify: `pyproject.toml`, `CMakeLists.txt`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp` (`version()`), `tests/python/test_greedy_nmm_validation.py`, `tests/cmake/consumer/CMakeLists.txt` (`find_package(fastpipo 0.19)`), `README.md` status line, `CHANGELOG.md` (0.19.0 section, Unreleased, without numbers yet), `docs/decisions.md` (rows dated the day of the commit), `.kiro/steering/structure.md` (`tools/`, `docs/api/`, `docs/guide/`, `docs/examples/`, `mkdocs.yml`, `requirements-docs.txt`, the two workflows), `.kiro/steering/tech.md` (docs stack, notebook pins, CI jobs `docs` and the `notebooks` workflow), `.kiro/steering/product.md` (roadmap line for v0.19)

- [ ] **Step 1:** Decision rows: API reference as generated Markdown with the site rendered from it (mkdocstrings not used, reason); site published on release tags only; notebooks by task, CPU, CC-BY/CC0 images, no DOTA/VisDrone, golden pins; the README as a front page; committing `benchmarks/results/v0.19/` and `docs/benchmarks.md` (reverses "no timed results are committed" of the 9 Dec 2026 row "Benchmark suite rebuilt by feature"); the load and GPU thresholds and `run --update`; claims without a benchmark keep dated numbers.
- [ ] **Step 2:** Bump versions; `/tmp/verify18.sh` adapted to 0.19 (`/tmp/verify19.sh`) runs the four full suites; C++ tests `cmake --build /tmp/cppb -j8 && ctest --test-dir /tmp/cppb`; mypy, clang-format, `tools/gen_api.py --check`, `mkdocs build --strict`, `python benchmarks/run.py run --suite quick --smoke --out /tmp/q19`.
- [ ] **Step 3:** Commit `release: 0.19.0 (unreleased): versions, decisions, steering`.

### Task 11: The full measurement, committed — then stop

**Files:**
- Create: `benchmarks/results/v0.19/` (JSON only), `docs/benchmarks.md` (generated)
- Modify: `.gitignore` (`!benchmarks/results/v0.19/`), `.github/workflows/ci.yml` (`python benchmarks/run.py page --check --out docs/benchmarks.md benchmarks/results/v0.19` next to the existing `page --check`), `mkdocs.yml` if needed

- [ ] **Step 1: Preflight.** In the spike env: `pip install --no-deps --no-build-isolation .` of the Task 10 commit (clean tree, `git status --porcelain` empty); `python benchmarks/run.py list --missing --suite full` prints nothing; `nvidia-smi` shows a GPU with no other process; `uptime` load ≤ 4. Pick that GPU with `CUDA_VISIBLE_DEVICES`.
- [ ] **Step 2:** `nohup python benchmarks/run.py run --suite full --out benchmarks/results/v0.19 > /tmp/full19.log 2>&1 &` (hours; follow `/tmp/full19.log`).
- [ ] **Step 3:** Exit code 1 (mismatch or error): use systematic-debugging; a library fix is its own commit and the whole Step 1-2 repeats in a new directory; a fix in one suite file reruns that file's benchmarks with `--update --allow-other-commit` and the decision is noted in the page header by the update record.
- [ ] **Step 4:** Every benchmark whose `conditions.busy` is non-empty is rerun with `--update` when the machine is quiet, until none is busy.
- [ ] **Step 5:** `python benchmarks/run.py page benchmarks/results/v0.19 --out docs/benchmarks.md`; `git grep -n -e "/home/" -e "jupyter-" -- benchmarks/results/v0.19 docs/benchmarks.md` is empty; `mkdocs build --strict`.
- [ ] **Step 6:** Commit `bench: full measurement on the final reference versions (benchmarks/results/v0.19, docs/benchmarks.md)`.
- [ ] **Step 7: Stop.** Report to the developer: a table of every claim of `benchmarks/README.md`'s claim inventory with the old and new number, and each sentence of `product.md` "Position" and "Selling point" that the new numbers no longer support. Wait for the developer's wording before Task 12.

### Task 12: Numbers replaced in every current claim

**Files:**
- Modify: `README.md` (Performance: 8-10 rows with their limits, link to `docs/benchmarks.md`; the "measured before v0.17" note removed), `docs/guide/*.md` and `docs/*.md` (except `decisions.md`) where a number is cited, `.kiro/steering/product.md` (Selling point numbers with the v0.19 run as the source; the developer's wording where Task 11 found a claim unsupported), `benchmarks/README.md` (claim inventory: new number and benchmark per row; "History" note), `CHANGELOG.md` (0.19.0 entry: Added, Changed, the measured headline numbers), `docs/decisions.md` (a row for any positioning change the developer decided)

- [ ] **Step 1:** For each row of the claim inventory, replace the number in every file that cites it with the number from `benchmarks/results/v0.19/<benchmark>.json` (median ratio range over the cases the sentence covers), keeping the sentence's limit; NMM and supervision soft-NMS sentences name the rule measured (SAHI 0.14.2, supervision 0.33).
- [ ] **Step 2:** Claims without a benchmark (CPU ≤ 1.5%, AVX2, grid) keep their number with a dated label naming the old source (`git show 4feadc5:...`).
- [ ] **Step 3:** `git grep -n -i "measured before v0.17\|4feadc5" -- README.md docs .kiro/steering benchmarks/README.md` lists only the dated labels of Step 2 and the History section; `mkdocs build --strict`; `python benchmarks/run.py page --check --out docs/benchmarks.md benchmarks/results/v0.19`; `tools/gen_api.py --check`.
- [ ] **Step 4:** Commit `docs: every current claim from the v0.19 measurement`.
