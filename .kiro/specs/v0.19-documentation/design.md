# Design: v0.19 — documentation and the full measurement

## Intent

v0.19 writes the documentation once and measures the benchmarks once, on the reference versions 1.0 ships with
(decision log, 9 Dec 2026, "Roadmap: benchmark suite first, reference versions next, documentation with the full
measurement last"). 0.3.0 and later are released together after v0.19, so this documentation is what users of the
first release since 0.2.0 read.

The reader is anyone who comes with a task of their own, not only users of one library: a SAHI or supervision user who
tiles dense images, someone who fuses TTA or ensemble outputs, someone who decodes raw ONNX or TensorRT outputs without
the training framework, someone doing pose or masks, and a new user who wants to see what FastPiPo does at all
(developer, 10 Dec 2026). Every feature FastPiPo has is reachable from the task it serves.

Today the README is 767 lines and holds the API detail of every feature; the performance numbers in the README,
CHANGELOG and `.kiro/steering/product.md` were measured before v0.17 and point at result pages that exist only at git
`4feadc5`. There is no documentation tooling. Docstrings are complete prose (reST-style ``code``, no Parameters
sections) and `fastpipo.__all__` lists the public API (59 names, including the `sahi`, `supervision` and
`ensemble_boxes` modules).

## Decisions (developer, 10 Dec 2026)

- **Both a Markdown reference in the repo and a website, from one source (option ก).** A script generates the API
  reference as Markdown files that are committed and checked in CI; mkdocs-material renders the website from the same
  files. No mkdocstrings for now (rejected: the reference would not be readable on GitHub and a docstring change
  would not show as a diff of the reference in the same pull request; griffe would not need a compiled build, so that
  was not the reason). The website is built on every CI run and published to GitHub Pages only from the release
  workflow on a tag, because PyPI holds 0.2.0 until the release and the website must not describe an API users cannot
  install. The developer enables Pages in the repository settings.
- **Notebooks by task, not by library**, nine of them (list below). Each opens with the task it serves, then the
  shortest working example, then the check against the reference.
- **Every notebook runs on a laptop CPU** with small models and freely downloadable images, and CI runs them all.
- **README becomes a front page** of about 150 lines; the detail moves to `docs/guide/` pages, one per task.
- **The full measurement** runs on the measuring machine with the v0.18 benchmark pins; its result directory and the
  page rendered from it are committed (this reverses "no timed results are committed" of the 9 Dec 2026 row "Benchmark
  suite rebuilt by feature"; a new decision row records it).

## Goals

1. `tools/gen_api.py` writes `docs/api/*.md` from `fastpipo.__all__`, the signatures and the docstrings;
   `--check` exits 1 when a file is out of date, and CI runs it.
2. `mkdocs.yml` (mkdocs-material) builds a site from `README.md` and `docs/` with `--strict` (broken links fail);
   CI builds it on every run; `release.yml` publishes it to GitHub Pages on a tag.
3. Nine notebooks under `docs/examples/`, committed with their outputs, executed in a new CI job `notebooks` on CPU.
4. `docs/guide/*.md`: the README detail moved by task, readable on GitHub and on the site.
5. The README rewritten as a front page (sketch below).
6. One full run of `benchmarks/run.py run --suite full` on the final references, committed as
   `benchmarks/results/v0.19/` (JSON) and `docs/benchmarks.md` (the rendered page; `page --check` covers it).
7. Every current claim (README, `docs/` other than the decision log, `.kiro/steering/product.md`) replaced by a number of that run,
   and the claim inventory in `benchmarks/README.md` updated; the "measured before v0.17" notes removed.
8. CHANGELOG 0.19.0, version 0.19.0, decision rows, steering (`product.md`, `tech.md`, `structure.md`).

## Non-goals

- New library features or API changes. A docstring that is wrong is fixed; a docstring that is only terse stays
  unless the generated page is unreadable without more text.
- Translations (repo rule: English only).
- Versioned documentation (one site for the latest release; mike or similar can come later).
- C++ API reference pages (the README's C++ section and the headers stay the C++ documentation).
- New benchmarks. The suite of v0.17 is measured as it is; a benchmark that fails is fixed, not replaced.
- GPU notebooks or notebooks on dense aerial imagery as their main input.

## Anti-goals

- A website that shows anything different from the Markdown in the repo.
- A notebook that fails on a clean CPU machine, or one CI does not run.
- A speed claim in a notebook (notebooks teach use; numbers live on the benchmark page with their limits).
- A current claim (README, `docs/` other than the decision log, steering, the CHANGELOG 0.19.0 entry) whose number does
  not come from the committed v0.19 run, or a number reworded to keep an old claim that the new run does not support.
  History keeps its numbers: released and earlier CHANGELOG entries and decision rows are records, not claims.
- Committing model weights, datasets, input image files, the private planning document or home paths. Notebook outputs
  may show CC-BY or CC0 images with their credit; they never show DOTA or VisDrone pixels.

## Constraints

- AGPL-3.0 weights (Ultralytics) are downloaded and run by the notebook on the user's machine, never committed; the
  notebook says so next to the download.
- Images: only images whose license allows redistribution of derived outputs, with the credit in the notebook. COCO
  val2017 images under CC-BY (credit per image from the COCO annotations' `license` and `flickr_url`) are the default.
  VisDrone (no stated license) and DOTA (academic use only) are not used by any notebook, so CI never accepts terms on
  the developer's behalf. Notebook 3 uses a CC-BY or CC0 aerial image (for example from Wikimedia Commons, license
  checked on the file page) and falls back to synthetic corners if none gives `yolo26n-obb` detections; notebook 9 uses
  a COCO image or a CC-BY/CC0 aerial image.
- Every download is pinned by URL and sha256 and cached; no notebook downloads at import time.
- The site build needs neither a C++ build nor an import of `fastpipo` (the API pages are already Markdown).
- `docs/decisions.md` is append-only.
- Benchmarks keep torch 2.11.0 / torchvision 0.26.0 (decision row of 10 Dec 2026); the machine is shared, so the run
  records the load average and a run with high load is repeated, not published.

## API reference (`tools/gen_api.py`)

- Input: `fastpipo.__all__`, `fastpipo.sahi.__all__`, `fastpipo.supervision.__all__`, `fastpipo.ensemble_boxes.__all__`
  (each module's own list), `inspect.signature`, `inspect.getdoc`; dataclass results list their fields.
- Output: one page per topic, for example `merge.md` (nms, nmm, greedy_nmm, soft_nms, fusion, results), `tiling.md`,
  `preprocess.md`, `masks.md`, `decode.md`, `keypoints.md`, `top_down.md`, `sahi.md`, `supervision.md`,
  `ensemble_boxes.md`, plus `index.md`. The topic of each name is a table in the script; a public name with no topic
  fails the script, so a new function cannot be left out.
- Docstrings are reST-style prose: double backticks become Markdown code; anything else is left as written.
- Deterministic output (sorted where the order is not given, no timestamps, no paths); a header says the file is
  generated and how to regenerate it.
- It imports `fastpipo`, so it needs the installed package; the CI step runs where the package is installed (the `test`
  job). Signatures of the drop-ins must not require SAHI, supervision or ensemble-boxes at import (they are lazy today).

## Website

- `mkdocs.yml` at the root: mkdocs-material, the navigation Home (README), Guides, Examples (notebooks rendered with
  mkdocs-jupyter, from the committed outputs, never executed during the build), API reference, Benchmarks,
  Semantics, Architecture, Decisions, Changelog.
- Pinned in `requirements-docs.txt`.
- README links are relative so they work on GitHub and on the site; the build uses `--strict`.
- Root files (`README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `benchmarks/README.md`, `benchmarks/DATA.md`) get onto
  the site through a small mkdocs hook (`docs/hooks.py`) that includes them unchanged and rewrites only link targets
  (`docs/guide/x.md` from the README becomes `guide/x.md` on the site, links to files outside the site become GitHub
  URLs of the release tag). The text a reader sees is identical; no copies are committed.
- CI: a `docs` step or job builds the site and uploads nothing. `release.yml`: a `docs` job after `publish-pypi` builds
  and deploys with the official Pages actions (`actions/upload-pages-artifact`, `actions/deploy-pages`) with
  `pages: write` and `id-token: write` on that job only.

## Notebooks (`docs/examples/`)

| # | Notebook | Task | Inputs (CPU) |
| --- | --- | --- | --- |
| 1 | `getting-started.ipynb` | what each group of functions takes and returns | synthetic arrays only |
| 2 | `tiled-detection.ipynb` | tiles on your own runtime, then SAHI and supervision | COCO image(s), `yolo26n` |
| 3 | `oriented-boxes.ipynb` | NMS / merge / soft-NMS on corners, `merge_tiles` on OBB | CC-BY/CC0 aerial image, `yolo26n-obb` (synthetic corners as the fallback) |
| 4 | `fusion-and-tta.ipynb` | WBF, soft-NMS, NMW, ensemble-boxes drop-in, 1D and 3D | TTA outputs of `yolo26n` on a COCO image; synthetic 1D/3D |
| 5 | `preprocessing.ipynb` | `Preprocessor`, resize modes, mapping boxes back | COCO image |
| 6 | `decoding.ipynb` | raw YOLO, DETR and torchvision outputs to detections | `yolo26n`, `facebook/detr-resnet-50`, `fasterrcnn_mobilenet_v3_large_320_fpn` |
| 7 | `classification-and-masks.ipynb` | `classify`, semantic and instance masks, mask NMS | `yolo26n-seg`, a small torchvision classifier and segmenter |
| 8 | `keypoints-and-pose.ipynb` | OKS NMS, YOLO-pose, top-down pose with SimCC | `yolo26n-pose`, RTMPose-t ONNX run with onnxruntime (no rtmlib install) |
| 9 | `ultralytics-tiling.ipynb` | Ultralytics' tile layout and merge without Ultralytics at inference | COCO or CC-BY/CC0 aerial image, `yolo26n` |

- Each runs in a few minutes on a CPU; the run time is stated in its first cell.
- Requirements in `docs/examples/requirements.txt`: the golden pins (torch 2.15.0 and torchvision 0.29.2 CPU,
  Ultralytics 8.4.231, transformers 5.27.0, SAHI 0.14.2, supervision 0.33.1, ensemble-boxes 1.0.11) plus onnxruntime and
  the notebook tools. rtmlib is not installed (its opencv-contrib-python conflicts with Ultralytics' opencv-python).
- "The check against the reference" means the reference the notebook already runs (SAHI, supervision, ensemble-boxes,
  Ultralytics, transformers, torchvision). Where the reference cannot be installed with the others (rtmlib, mmpose), the
  notebook says the goldens check it and names the test file.
- Committed with outputs; images in outputs kept small (PNG at a modest size) so the repository does not grow much.
- CI job `notebooks`: installs the package and `docs/examples/requirements.txt`, executes every notebook with nbclient
  (timeout per cell), caches the downloads with `actions/cache`, fails on any error. It runs when `python/`,
  `docs/examples/` or the workflow changes, and weekly.
- The job checks that the notebooks execute without error; output cells are not compared byte for byte, because model
  runtimes differ across machines.

## Guides and README

`docs/guide/` holds the README detail by task: `tiling.md`, `oriented.md`, `fusion.md`, `preprocessing.md`,
`masks.md`, `decoding.md`, `keypoints.md`, `top-down-pose.md`, `ultralytics-tiling.md`, `cpp.md`, `input-rules.md`
(input rules and the API conventions of 0.10). Content moves; it is not rewritten beyond what moving needs, except
numbers (Goal 7).

README sketch:

```text
# FastPiPo
  one paragraph: what it does, for whom, what it does not do (not CPU/edge speed, not "fast NMS")
## Install
## What it does        table: task -> 3-5 line example -> guide and notebook links
## Performance         8-10 rows of the v0.19 run with their limits -> docs/benchmarks.md
## Correctness         references and versions matched bit for bit -> docs/semantics.md
## C++ library / Contributing / Citing / License
```

## Full measurement

- Environment: the benchmark pins of `requirements-bench.txt` (SAHI 0.14.2, supervision 0.33.1, ensemble-boxes 1.0.11,
  Ultralytics 8.4.231, transformers 5.27.0, torch 2.11.0+cu126, torchvision 0.26.0) and FastPiPo 0.19.0 built from the
  commit that is measured; derived inputs rebuild by themselves (keys include library versions).
- The run happens after every code change of v0.19 (library, benchmark suites and their `notes=`, version 0.19.0);
  only documents change after it.
- `python benchmarks/run.py run --suite full --out benchmarks/results/v0.19`, then `page` into `docs/benchmarks.md`.
  The results directory pattern is git-ignored; `benchmarks/results/v0.19/` is an explicit exception.
- Load: the harness records the 1-minute load average and, per GPU, `nvidia-smi` utilization and the other processes'
  memory, at the start of every benchmark (new harness code; `run.json` and the page show it). A benchmark whose
  load average exceeded 4 (64 cores; earlier runs were at about 2) or whose GPU had another process is rerun before
  publishing. A rerun of single benchmarks goes into the same directory with `run.py run <name> --out` and the page
  states the time of each.
- A reference mismatch stops the measurement: it is debugged (systematic-debugging) and fixed in its own commit; a
  library fix means the whole full suite is run again, a fix in one suite file means that file's benchmarks.
- **Stop point:** after the run and before any document is rewritten, the results are reported to the developer. If a
  number no longer supports a sentence of `product.md`'s "Selling point" or "Position" (for example array-native end
  to end below 1.3x on the densest image, or the drop-in without a gain), the developer decides the new wording; the
  positioning is a developer decision in the binding log.
- The numbers that changed meaning (NMM now follows SAHI 0.14.2; supervision 0.33's soft-NMS re-selects) are stated as
  measured, with the rule they measure.
- Claims without a benchmark keep their number with a dated label, as the v0.17 row "Benchmark suite rebuilt by
  feature" decided: the CPU "post-processing at most 1.5% of total time" sentence (step 0, not ported), and the
  AVX2 and grid numbers, which live only in CHANGELOG history (`benchmarks/README.md`, "Not ported").

## Builder check (10 Dec 2026)

A fresh reader asked seven questions; the project or a call of the agent answers each, folded into the sections above:
historical numbers stay (anti-goals, "Full measurement"); no DOTA or VisDrone in notebooks (constraints); the run comes
after every code change, with the rerun rule (full measurement); a stop point for the developer when the positioning
no longer holds (full measurement); the notebook pins and the reference check without rtmlib (notebooks); the load and
GPU thresholds (full measurement); a link-rewriting hook for root files (website).

## Left to the builder

- The exact topic table of the API pages and the page names.
- mkdocs plugins beyond mkdocs-material and mkdocs-jupyter, theme settings, and whether the site build is its own job
  or a step of `lint`.
- The exact COCO images (license and credit checked from the annotations), and a clearly licensed dense or aerial image
  if one exists.
- Which small torchvision classifier and segmenter notebook 7 uses.
- How downloads are cached for notebooks (a small helper in `docs/examples/` or the benchmark catalogue).
- The task order and commit split; the measurement runs last, after the code of v0.19 is final.
