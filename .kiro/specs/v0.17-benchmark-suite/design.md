# Design: v0.17 — benchmark suite

## Intent

FastPiPo is meant to be an open-source project that other people can work on easily. Its benchmarks are the
evidence behind every speed claim in the README, and today only the original developer can run them:

- `benchmarks/python/` holds 47 files (about 9,200 lines) with four roles mixed together: 16 timing scripts, 9
  reference probes (`probe_*`, `v0_*_step0`, which check reference semantics, not speed), 13 `summarize_*` scripts
  whose Markdown is pasted into READMEs by hand, and tools (`check_dist.py`, `bench_simd.py`) that CI uses.
- Several scripts are named after a version (`bench_v0_4.py`) rather than the feature they measure.
- Flags differ between scripts (`--repeat` / `--repeats`, `--model` / `--weights`, `--images` / `--dota-val` /
  environment variables in `run_*.sh`); two default to `/tmp/fastpipo-day2`.
- `benchmarks/results/README.md` lists 6 of the 21 result directories.
- Where each dataset and model comes from is spread over 21 READMEs, in different detail.

The measurement core is sound and stays: `bench_common.interleaved()` (variants interleaved, median and p95),
`env_info()` and `write_report()`; every script imports and runs `--help` on 0.16.0 (checked 9 Dec 2026).

v0.17 rebuilds the suite around features with one command, one way to add a benchmark, and one catalogue of every
dataset and model with its source, license and checksum, so that anyone can download the inputs and reproduce a
number. The old results and scripts may be deleted: nothing is released and 1.0 is not reached (developer,
9 Dec 2026).

## Roadmap change (developer, 9 Dec 2026)

Option "ข" of the conversation, logged as a new row in `docs/decisions.md`:

- v0.17 benchmark suite (this document), checked with the `quick` suite and a smoke run of every benchmark.
- v0.18 newer reference versions (SAHI 0.14.2 default and the other pins), as before.
- v0.19 documentation (API reference, example notebook, benchmark page) together with the one full measurement
  on the final reference versions; the README and steering numbers are replaced then.
- 0.3.0 and later are released after v0.19 (was "after v0.18").

Reason: measure once, on the reference versions 1.0 ships with, and write the documentation once.

## Goals

1. One entry point, `python benchmarks/run.py`, with subcommands `list`, `fetch`, `run` and `page`.
2. Benchmarks grouped by feature; adding one means writing one registered function in the matching file.
3. A catalogue of every external input (dataset, model, checkpoint, code clone) with name, version, source URL,
   license, citation, checksum, size, fetch method and the benchmarks that use it, rendered to
   `benchmarks/DATA.md`.
4. `fetch` downloads every input that has a public, stable URL, verifies its checksum, and never redistributes data.
5. A `quick` suite that runs on CPU with pip-installable references and synthetic data in about 10 minutes, so a
   newcomer can check the level 1 and 2 claims on their own machine.
6. A benchmark page generated from result JSON only (no number typed by hand), with machine, versions and level on
   every number.
7. CI keeps the suite from rotting: a smoke run of the CPU benchmarks at the smallest size, and a check that the
   generated files are up to date.

## Non-goals

- The published full measurement (v0.19).
- The documentation site, API reference and notebook (v0.19).
- Changes to the library, its bits or its tests' criteria.
- A benchmark framework (asv, pyperf) or a continuous performance history.

## Anti-goals (failure even if it works)

- A page that shows only the favorable cases. Every number keeps the limits product.md requires (for example
  v0.16's 0.97–1.02x end to end, no gain for 3D end to end).
- A synthetic or single-machine number presented as final, or a number without its level, machine and versions.
- A changed timing protocol, so numbers are no longer comparable in kind with the ones they replace.
- Data, weights or AGPL code in the repository; downloading data without the user accepting its license.

## Constraints

- Python 3.10+ (no `tomllib`; the catalogue and registry are Python modules).
- The package's runtime dependency stays `numpy>=1.26`; benchmarks are not in the wheel or the sdist
  (`check_dist.py` keeps checking that).
- Ultralytics is AGPL-3.0: benchmarks may call it, never copy it. AGPL weights are downloaded at run time, never
  committed.
- Rules of `tech.md` "Testing and benchmarks" stay: three levels reported separately, SAHI numba warmed up and
  selected explicitly as the baseline, "vs auto" only as a separate labeled number, powerboxes as the NMS baseline,
  torchvision `batched_nms` labeled as a different algorithm, box counts from domain-trained models, median and p95
  with machine, versions and thread count.
- Every FastPiPo result is still compared with the reference before it is timed, as the scripts do today.
- `docs/decisions.md` rows are never edited; rows that name deleted paths stay as history.

## Approaches considered

1. Keep the scripts in place, add a registry and `run.py` over them, unify flags with aliases. Least change; keeps
   old paths valid. Rejected: it preserves version-named files and per-script CLIs, which is what makes the suite
   hard to contribute to, and keeping old paths no longer matters once old results may go.
2. **Rebuild by feature on the existing harness (chosen).** Feature files, one decorator, one CLI, generated page and
   catalogue; the timing protocol and reference checks are moved, not rewritten. Large diff, but the measurement code
   is ported, so the risk is in plumbing, not in numbers.
3. Rewrite on asv or pyperf. Rejected: neither interleaves a FastPiPo variant with its reference run by run (pyperf
   runs each benchmark in its own worker processes), asv needs a build per commit and a quiet dedicated machine, and
   the numbers would no longer be comparable in kind.

## Design

### Layout

```text
benchmarks/
├── README.md            # how to install, list, fetch, run, read results, add a benchmark
├── DATA.md              # generated from harness/catalogue.py: every dataset and model, source, license, citation
├── run.py               # the CLI
├── requirements-quick.txt   # CPU-only references for the quick suite (no torch if the quick benchmarks allow it)
├── harness/
│   ├── timing.py        # interleaved(), summarize(), guarded_warmup(), cuda_sync() (moved from bench_common)
│   ├── report.py        # env_info(), report schema, write/read
│   ├── registry.py      # @benchmark, Benchmark, suites, needs
│   ├── catalogue.py     # Source entries (datasets, models, checkpoints, clones)
│   ├── fetch.py         # download, checksum, unpack into the cache, license acceptance
│   ├── synthetic.py     # moved from benchmarks/datasets/synthetic.py
│   ├── references.py    # SAHI / supervision reference runners and ambiguity checks (moved from bench_common)
│   └── page.py          # results -> Markdown page
├── suites/
│   ├── merge.py         # HBB NMS / NMM / greedy NMM vs SAHI, supervision, powerboxes; grid
│   ├── tiling.py        # tile_grid / crop_tiles vs SAHI and supervision; merge_tiles end to end (SAHI, InferenceSlicer)
│   ├── ultralytics.py   # Ultralytics tile layout and merge, mosaics
│   ├── obb.py           # oriented NMS / greedy NMM vs supervision
│   ├── fusion.py        # soft-NMS, WBF, NMW (HBB, rotated, quadrangle, 3D, 1D) vs ensemble-boxes and supervision
│   ├── preprocess.py
│   ├── masks.py         # mask NMS / NMM, decoders, IoU, nearest modes, crop windows
│   ├── decode.py
│   ├── keypoints.py
│   └── top_down.py
└── results/
    └── <run-id>/        # one directory per run: one JSON per benchmark, run.json (machine, versions, suite, git)
```

The file names under `suites/` are the builder's to adjust, as long as each file is one feature and no file is named
after a version.

`tools/check_dist.py` and `tools/bench_simd.py` move out of `benchmarks/` (they are packaging and CI tools); CI and
release paths are updated. The reference probes that CI runs (`v0_4_step0.py`, `v0_5_step0.py`, `v0_6_step0.py`) are
tests of reference behavior and move to `tests/python/reference/` as pytest tests, run in the same CI jobs. The other
probes (`probe_*.py`, `obb_step0.py`, `step0_end_to_end.py`) answered one-off questions whose answers are in the decision
log and the golden tests; they are deleted. The `summarize_*` scripts, `run_*.sh` and the old scripts are deleted after
their benchmarks are ported.

Golden tests import the reference helpers from `benchmarks/harness/references.py` and the synthetic sets from
`benchmarks/harness/synthetic.py` (today `bench_common.py` through `tests/python/golden/sahi_reference.py`, and
`benchmarks/datasets/synthetic.py`); `structure.md` is updated.

### What is ported (developer, 9 Dec 2026: option "ข")

A configuration is ported when it backs a number that a user reads, or the stated limit of such a number:

- every speed number in `README.md` (the "Performance" tables, the bullets at the top, and the by-product numbers in
  the feature sections: preprocessing 2.6–7.9x, `resize_masks(output="crop")` 25–46x, the v0.16 0.97–1.02x and its
  2–40 ms merge share) and in `.kiro/steering/product.md` "Selling point";
- the rows those numbers are bounded by: imgsz 1280 batch 1, the sparse and median-density images, the drop-in-only
  SAHI path, the 3D end-to-end "no measurable gain", the one large image with few boxes in the v0.5 TTA, the
  slow-inference `InferenceSlicer` rows;
- what `tech.md` requires next to them: SAHI numba warmed up as the baseline, "vs auto" as a separate labeled number,
  powerboxes for NMS, torchvision `batched_nms` labeled as a different algorithm;
- the by-product numbers in each version's results README that the README or CHANGELOG repeats.

Not ported: the stage breakdown (`array_native_sliced.py --breakdown`), the spike gate rows, step 0 time shares, the
`conf` 0.001 runs, the grid before/after comparison, and any part no user-facing text cites. Their answers stay in
the decision log and in git history.

The first plan task builds the claim inventory: every number above, with the file and line that states it, the
old result it came from, and the registered benchmark that will reproduce it. The inventory goes into
`benchmarks/README.md` and becomes the checklist v0.19 replaces the numbers from. A number with no benchmark after the
port is a port gap, not a deletion.

### Registry

```python
@benchmark(
    name="merge.greedy_nmm.synthetic",      # unique, dotted: <suite>.<what>.<input>
    level="kernel" | "postprocess" | "end_to_end",
    needs=("cpu",) | ("gpu",) and catalogue ids, e.g. ("gpu", "visdrone-det-val", "visdrone-yolo26n"),
    suites=("quick", "full"),               # "full" always; "quick" only for CPU + synthetic + pip references
    params={...},                            # sizes, thresholds, repeats; overridable from the CLI
    quick_params={...},                      # the smaller sizes of the quick suite
)
def bench_greedy_nmm_synthetic(ctx) -> list[Case]: ...
```

A benchmark returns cases; each case names its variants (FastPiPo first, then each reference), checks equality
before timing, and is timed with `interleaved()`. The ported functions keep each script's current inputs,
thresholds and repeat counts as their `full` parameters.

### CLI

```text
python benchmarks/run.py list [--suite quick|full] [--missing]     # benchmarks, needs, what is missing locally
python benchmarks/run.py fetch <id>... | --all [--accept-license]   # catalogue ids
python benchmarks/run.py run --suite quick|full | <name-or-glob>... [--smoke] [--device cuda:0] [--out DIR]
python benchmarks/run.py page [RUN_DIR...]                           # writes benchmarks/results/README.md
```

- `run` skips a benchmark whose needs are missing and prints which input is missing and the `fetch` command; it
  never fails silently and exits non-zero only on a real error or a reference mismatch.
- `--smoke` runs every case once at the smallest size, without timing claims (for CI and for checking a port).
- Inputs live in a cache directory, `FASTPIPO_BENCH_DATA` (default: the platform user cache directory, for example
  `~/.cache/fastpipo-bench`), never in the repository.
- Thread counts follow today's rule (FastPiPo single-threaded; reference thread counts recorded); the run records
  them in `run.json`.

### Catalogue and `DATA.md`

Each entry: id, name, version or date, kind (dataset, model, checkpoint, code), source URL, license (as stated by
the source, with its URL), citation, checksum (sha256), size, fetch method (`auto` or `manual`), manual steps when
`manual`, and the benchmarks that use it (computed from the registry). `DATA.md` is generated from the catalogue, and
CI checks it is up to date.

Known inputs today (the builder audits every ported benchmark and completes the list; licenses are taken from the
source, never guessed):

| Input | Source today | Fetch |
| --- | --- | --- |
| VisDrone2019-DET-val | Ultralytics assets release `VisDrone2019-DET-val.zip` | auto |
| DOTA8, DOTA-v1.0 | Ultralytics assets release `dota8.zip`, `DOTAv1.zip` (academic use only) | auto |
| LUNA16 subset0 and the MONAI data split | Zenodo record 3723295 (CC BY 4.0), MONAI split files | auto |
| THUMOS14 I3D features and ActionFormer checkpoint | ActionFormer's Google Drive links (gdown) | auto if the links allow it, else manual |
| ActionFormer code | its GitHub repository at a pinned commit | auto (git clone) |
| `visdrone-yolo26n` | Hugging Face `dronefreak/visdrone-yolo26n` (AGPL-3.0) | auto |
| `yolo26n.pt`, `yolo26n-obb.pt`, YOLOv8m-seg | Ultralytics assets release (AGPL-3.0) | auto |
| MONAI `lung_nodule_ct_detection` 0.6.9 | MONAI model zoo / Hugging Face mirror (Apache-2.0) | auto |
| rtmlib / transformers models used by the top-down and decode benchmarks | their hubs | auto |

`fetch` prints the license and terms of each input and downloads only after `--accept-license` (stdin is closed in
CI and agents) or an interactive yes. Datasets marked academic or non-commercial say so in `DATA.md` and in the
`fetch` prompt.

### Derived inputs (agent's call)

Some inputs are built, not downloaded: the captured raw per-tile outputs of the "real" level 1 and 2 sets
(`capture_raw.py` today) and the mosaics stitched from fixed image lists (`make_mosaic.py`, the `DENSE16` / `DENSEST` /
`FULLHD` / `MEDIAN` lists of `run_day2.sh`, the v0.16 densest-by-annotation mosaics). The catalogue gets a third kind,
`derived`, with its recipe (the catalogue ids it is built from, the image list or the selection rule, and the builder
function). `run` builds a missing derived input before the benchmarks that need it and caches it under
`FASTPIPO_BENCH_DATA/derived/`, keyed by the checksums of its sources and, for captures, by the torch, CUDA and
Ultralytics versions and the device; `list --missing` shows what would be built. Captures need a GPU, so a contributor
without one can reproduce the synthetic level 1 and 2 numbers but not the "real" ones; `DATA.md` and the page say so.
Captured outputs are never committed or redistributed (they are derived from the datasets and AGPL models).

### Shared code with the tests (agent's call)

Dependencies point one way: tests may import `benchmarks/harness/`, benchmarks never import `tests/`. The Ultralytics
test shim (`tests/python/golden/ultralytics_shim.py`) moves to `benchmarks/harness/ultralytics_shim.py`; the shim tests
and goldens import it from there.

### Results and the page

- `run.json` per run: suite, git commit and dirty flag, FastPiPo version, machine (CPU, logical CPUs, GPU, OS),
  Python, library versions, thread counts, load average at start and end, `FASTPIPO_BENCH_DATA` contents used
  (ids and checksums). Each benchmark JSON: config, cases, variants, median and p95 in ms, equality outcome.
- `page` renders `benchmarks/results/README.md` from the run directories it is given: per suite and level, FastPiPo
  against each reference, the ratio of medians, and a header that names the machine and says the numbers come from one
  machine. Limits and prose per benchmark come from a `notes` string in the registry, not from the page builder.
- v0.17 commits no timed results. The old `benchmarks/results/*` directories are deleted in v0.17 together with
  the scripts that produced them; until v0.19 the README "Performance" section and `product.md` keep their numbers
  with a note that they were measured before v0.17 and are re-measured in v0.19 (the old files stay reachable in git
  history at commit `4feadc5`).

### CI

- A `bench-smoke` step in the `test` job (Linux x86_64, Python 3.12): `run.py run --suite quick --smoke` with
  `requirements-quick.txt`, then `run.py page` on that run into a temporary path, discarded.
- The `lint` job checks that `benchmarks/DATA.md` matches the catalogue.
- Reference probe tests run where the probe scripts run today.

### Documentation in v0.17

`benchmarks/README.md` (how to run and add a benchmark), `CONTRIBUTING.md` (points to it; replaces the line "numbers
need `benchmarks/python`"), `structure.md` and `tech.md` (new paths), `docs/decisions.md` (roadmap row, suite row),
CHANGELOG `0.17.0 - unreleased`, version 0.17.0 in the six places of v0.16.

Requirements (agent's call): `benchmarks/requirements-quick.txt` holds the CPU-only references of the quick suite;
`requirements-bench.txt` keeps plain version pins (no `+cu126` local versions, so CPU and macOS installs work) and
`benchmarks/README.md` names the PyTorch index for a CUDA build. v0.17 changes the torch pin to 2.11.0 / torchvision
0.26.0, the newest pair that runs on the measuring machine's driver (2.13.0 does not); v0.18 revisits every pin with
the reference versions, and v0.19 measures with what v0.18 pins.

### Verification

- Every ported benchmark runs with `--smoke` on this machine, GPU and data benchmarks included, with the reference
  equality checks passing.
- For a sample of ported benchmarks (at least one per suite), the `full` parameters are run on this machine and their
  ratios compared with the old JSON, before the old results are deleted (task order). This is a recorded comparison,
  not a gate (agent's call): the old runs used other commits, torch versions and machine load and hold one run each, so
  a ratio within 25% of the old one counts as consistent, and a larger gap is investigated until it is explained by
  the environment or found to be a port error (which is fixed). The comparison table goes into
  `benchmarks/README.md`'s history note, not into the decision log.
- The quick suite finishes in about 10 minutes on this machine; the time is recorded.
- The full Python and C++ test suites pass after the moves (golden imports, reference tests).

## Calls made by the agent (for the developer to check)

- Delete old results and scripts in v0.17, keep the README and steering numbers with a "measured before v0.17" note
  until v0.19.
- Move CI probes to `tests/python/reference/`, delete the one-off probes.
- Cache directory outside the repository, `FASTPIPO_BENCH_DATA`.
- Automatic fetch with explicit license acceptance.
- Pin `requirements-bench.txt` to the versions that run on the measuring machine.
- No timed results committed in v0.17.
- Derived inputs (captures, mosaics) as a cached `derived` catalogue kind built by `run`; no redistribution.
- Benchmarks never import `tests/`; the Ultralytics shim moves to `benchmarks/harness/`.
- Plain pins in `requirements-bench.txt` (torch 2.11.0 / torchvision 0.26.0), CPU-only `requirements-quick.txt`.
- The old-ratio comparison is recorded, not a gate; within 25% counts as consistent.

## Left to the builder

File names inside `suites/`, the exact JSON field names, the page's table layout, how a benchmark declares its notes,
and how the port splits the work into tasks.
