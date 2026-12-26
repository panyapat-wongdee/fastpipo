# Benchmarks

Every speed claim of FastPiPo comes from this suite. It measures FastPiPo against the libraries it reproduces (SAHI,
supervision, ensemble-boxes, Ultralytics, rtmlib, torchvision) on the same inputs, checks first that the results are equal,
and reports three levels separately: **kernel** (the algorithm core), **postprocess** (the whole post-processing call) and
**end to end** (with model inference). Numbers are single-machine measurements, never final: the page says which machine.

```bash
pip install -r benchmarks/requirements-quick.txt          # after installing FastPiPo; CPU only, no torch, no downloads
python benchmarks/run.py list                             # every benchmark, what it needs, what is missing here
python benchmarks/run.py run --suite quick                # about ten minutes on a CPU; results in benchmarks/results/<run>/
python benchmarks/run.py page benchmarks/results/<run> --out my-run.md
```

`quick` runs the CPU benchmarks on synthetic data: levels 1 and 2 of the merge, fusion, preprocessing, mask-window and pose
benchmarks. It does not reproduce the end-to-end numbers, which need a GPU, public datasets and model weights.

## The full suite

```bash
pip install -r requirements-bench.txt          # the reference versions of the golden tests, torch with CUDA
python benchmarks/run.py fetch --all           # shows each license and asks before it downloads (--accept-license in scripts)
python benchmarks/run.py run --suite full      # benchmarks whose inputs are missing are skipped, with the fetch command
python benchmarks/run.py run "obb.*" --smoke   # every case once at the smallest size: checks a change, measures nothing
```

- **Inputs** live in a cache directory outside the repository: `FASTPIPO_BENCH_DATA` (default `~/.cache/fastpipo-bench`,
  `%LOCALAPPDATA%\\fastpipo-bench` on Windows). [`DATA.md`](DATA.md) lists every dataset, model, checkpoint and clone with its
  source, version, license, citation and checksum. Some datasets are for academic use only (DOTA, VisDrone has no stated
  license) and AGPL-3.0 weights are only downloaded and run, never committed or redistributed. `fetch` prints the license and
  terms first and downloads only after you accept them; it verifies the sha256 and never leaves a partial file. Inputs without a
  stable public URL (THUMOS14 on Google Drive, the MONAI bundle) are verified after you place them (`fetch <id>` says where).
- **Derived inputs** (the raw per-tile outputs of a model on the VisDrone and DOTA images, the mosaics, the LUNA16 scans of
  fold 0) are built on demand by `run`, cached under `derived/` and keyed by their sources, library versions, device and the code of their builder. They
  need a GPU where a model runs.
- **GPU or not**: benchmarks that need one are skipped on a CPU machine; the synthetic CPU benchmarks run anywhere.
- A **reference mismatch** (FastPiPo differs from the library it reproduces) fails the run with exit code 1 and names the case;
  a case whose result differs only where the reference orders tied scores unstably is reported as `ambiguous:<n>`.

## On Google Colab

Published numbers are measured on a Google Colab T4 (High-RAM) runtime, a machine anyone can rent, and not on a developer's own. The
driver uses Google's [`colab` command line](https://github.com/googlecolab/google-colab-cli) (Linux and macOS, Python 3.12+):

```bash
pip install google-colab-cli && colab sessions                                  # signs in on the first call
python benchmarks/colab.py trial --out trials                                   # the quick suite on three fresh VMs
python benchmarks/colab.py full --out benchmarks/results/<run> --accept-license # the full suite; read DATA.md first
python benchmarks/colab.py full --out benchmarks/results/<run> --accept-license --again NAME...  # some of it again, at this commit
```

- The VM gets the committed state of this checkout and builds FastPiPo from it, in its own Python 3.12 environment. The
  commit need not be pushed. The driver itself needs nothing but the standard library.
- `trial` says whether the VMs agree: it fails when the hardware differs or when more than one ratio in ten is over 10% from
  the median of the runs.
- `full` runs one benchmark at a time and downloads the results after each. After a lost VM the same command goes on with
  what is missing. A run holds times of one kind of machine only: a VM with another CPU or GPU is refused.
- Colab may have no GPU of the wanted kind free (an L4, `--gpu L4`, often is not), and may give an account one GPU at a
  time. `--wait HOURS` asks again every five minutes;
  waiting costs nothing.
- Commands run on the VM on their own, and the driver asks for their output, so a dropped connection loses nothing.
  With `full --keep` the VM stays on after an error, and the same command goes on with it.
- VMs use compute units of the signed-in account until they are stopped. The driver stops its VM at the end, also after an
  error; if it was killed, use `colab sessions` and `colab stop -s NAME`.
- The sign-in token reaches further than Colab (the `cloud-platform` scope). On a machine you share, sign out with
  `colab logout` when the run ends.
- Without the command line: clone the repository in a Colab notebook and run
  `!python fastpipo/benchmarks/colab_vm.py setup quick` and `!python fastpipo/benchmarks/colab_vm.py bench --suite quick`,
  then download `out.tar.gz`.

## Results

`run` writes a directory under `benchmarks/results/` (git-ignored): `run.json` (suite, machine, versions, thread counts, load
average, the inputs used with their checksums; `FASTPIPO_BENCH_MACHINE` sets a label for the machine) and one JSON per benchmark (cases, variants, median and p95 in ms, the
equality check, the notes that state each number's limits). `python benchmarks/run.py page <run directory>` renders them;
`benchmarks/results/README.md` is the page without a run (the list of benchmarks). The timing protocol is the one of the
original scripts: variants of a case are interleaved (the order rotates each repeat), garbage collection is off inside the
timed call, SAHI's numba backend is warmed up and selected explicitly as the baseline ("vs auto" is a separate labeled number),
and a reference call slower than 60 s is skipped with a note.

Thread counts: every variant of a case is first timed with FastPiPo at 1 thread (`stats`), then every FastPiPo variant again at a second thread count (`stats_default_threads`, with
`fastpipo_threads.default`): `fpp.get_num_threads()` when the run starts if that is above 1 (`FASTPIPO_NUM_THREADS` or
an explicit setting), otherwise the physical cores available, at most 8 (FastPiPo's own default is 1 since 0.21.0). References do not use FastPiPo's threads and are timed once. The page labels each FastPiPo
row `(1 thread)` or `(N threads)`, and `run.json` records the default and the physical cores available.

Every benchmark also records the machine's conditions at its start and end: the 1-minute load average and, per GPU,
`nvidia-smi` utilization and the other processes on it (this run excluded). The page prints them under the benchmark's
heading and marks a benchmark **busy** when the load average exceeded 4, or when another program's process on its GPU
computed (above 10% utilization at the start) or appeared during the benchmark; idle processes that only hold memory are
named but do not count. Before the start sample of a GPU benchmark the runner synchronizes CUDA and waits 2 s, so
the previous benchmark's own GPU work is not counted; a GPU that cannot be observed (no `nvidia-smi`, or UUIDs in
`CUDA_VISIBLE_DEVICES`) is recorded and shown as unknown, not as quiet. Each update record also stores the Python and
library versions it ran with. A busy
benchmark is rerun before its numbers are published, into the same directory:

```text
python benchmarks/run.py run NAME_OR_GLOB... --out benchmarks/results/<run> --update
```

`--update` with benchmarks the run does not have yet continues it (a run made in parts). Otherwise it replaces the selected benchmarks' JSON files and run.json entries and appends an `updates` record (names,
time, commit); the page lists each rerun. It refuses a commit or a dirty working tree other than the run's unless
`--allow-other-commit` is given.

## Adding a benchmark

One function in the file of its feature under `benchmarks/suites/`:

```python
from benchmarks.harness.registry import Case, Context, benchmark

@benchmark(
    name="merge.greedy_nmm_kernel.synthetic",   # <suite>.<what>.<input>
    level="kernel",                             # kernel | postprocess | end_to_end
    needs=("cpu",),                             # "gpu" and catalogue ids; "quick" is only for CPU-only benchmarks
    suites=("quick",),
    params={"sizes": (500, 2000), "warmup": 3, "repeats": 30},
    smoke_params={"sizes": (100,)},
    notes="What is measured and where the number stops holding.",   # shown under the table on the page
)
def run(ctx: Context):
    for n in ctx.params["sizes"]:
        boxes = make_boxes(n)
        yield Case(
            name=f"uniform_{n}", config={"n": n},
            variants={"fpp_array": lambda: fpp.greedy_nmm(boxes, ...), "sahi_numba": lambda: sahi_call(boxes)},
            check=lambda: check_equal(boxes),      # returns "equal" or "ambiguous:<n>", raises AssertionError on a mismatch
            pairs={"fpp_array": "sahi_numba"},     # the ratio on the page: reference median over FastPiPo median
        )
```

Rules: compare FastPiPo with the reference **before** timing (`check`; where no comparison is possible in the benchmark itself the case says `unchecked` on the page and the golden tests under `tests/python/golden/` are the gate); yield cases one at a time so a big case is freed before
the next is built; put the limit of a number in `notes`; add the catalogue entries of new inputs to
`benchmarks/harness/catalogue.py` (license and checksum copied from the source, never guessed) and run
`python benchmarks/run.py data` and `python benchmarks/run.py page`; CI checks both files are up to date.

## Layout

```text
benchmarks/
  run.py              the command line: list, fetch, run, page, data
  colab.py            the suite on a Google Colab VM; colab_vm.py is its part on the VM
  DATA.md             generated: every external input
  requirements-quick.txt
  harness/            timing protocol, report, registry, runner, catalogue, fetch, derived inputs, page, references
  suites/             one file per feature: merge, tiling, obb, fusion, fusion_oriented, fusion_nd, preprocess, masks,
                      keypoints, top_down, ultralytics
  results/            run directories (git-ignored) and the generated README.md
tools/                check_dist.py (wheel and sdist contents), bench_simd.py (AVX2 against baseline loops, run on Windows CI)
tests/python/reference/   the probes of reference behavior the bit-exact implementations depend on
```

## The published run

Every current speed number in the README, `docs/`, `AGENTS.md` and the product description comes from one committed run,
`benchmarks/results/v0.25/` (page: `docs/benchmarks.md`), made on 25 Dec 2026 with `benchmarks/colab.py full` on a Google
Colab T4 High-RAM runtime: Tesla T4 (15 GB), Intel Xeon at 2.00 GHz with 8 logical CPUs (4 cores), 51 GB of memory,
FastPiPo 0.24.0 at 1 and at 4 threads, SAHI 0.16.0, supervision 0.34.2, Ultralytics 8.4.254 and ensemble-boxes 1.0.11. With the
parts measured again it has 43 benchmarks and 482 cases, no error; every case that is compared with its reference is equal (7 only
up to tied scores or threshold pairs, `ambiguous`). The p95 is 7.1% above the median in the middle case, 15.3% at the 90th
percentile and 61% at worst.

Parts of it were measured again with `--again`, on other VMs of the same kind and with FastPiPo 0.25.0:

- 25 Dec 2026, commit `ad3f581`: `fusion.nd.e2e.luna16`, which the first run left out. Until 0.25.0 that benchmark sent a whole CT
  scan through the MONAI detector at once, more than the T4's memory holds; it now uses the bundle's sliding window.
- 26 Dec 2026, commit `dc1bd12`, with SAHI 0.18.0 and Ultralytics 8.4.259: the 23 benchmarks whose timed code changed in 0.25.0,
  or that are new in it. These are all of `fusion.*` but LUNA16, `obb.*` and `masks.*`, `overhead.call.synthetic`,
  `tiling.inference_slicer.supervision` and `merge.supervision_filters.synthetic`.

The other 19 (SAHI merging and tiling, preprocessing, pose, Ultralytics tiling) are of the first run: 0.25.0 does not change
what they time, and the merge kernels of SAHI 0.18.0 are those of 0.16.0. LUNA16 was not repeated on 26 Dec: the change is
under a millisecond of a call of 158 s. The page lists each part with its commit and versions.

Older numbers (CHANGELOG entries and decision rows of released versions) are records of other machines and older reference
versions, not claims. Their runs, tables and scripts are in the git history: `git show f1cc3fe:benchmarks/README.md` has the
claims of v0.17 to v0.21, commit `4feadc5` the scripts and results before v0.17.

## Claims and where they are measured

The numbers are ratios of medians, reference over FastPiPo at 1 thread (above 1 means FastPiPo is faster). K kernel,
P postprocess, E end to end. A claim without a benchmark is a gap to close.

### Merge and tiling

| Claim | v0.25 number | Benchmark | Level |
| --- | --- | --- | --- |
| Greedy NMM vs SAHI numba, drop-in class | 4.5×–16× from 1,000 synthetic boxes (4.0×–5.1× at 500); real sets 3.1× (210 boxes), 4.4×–7.6× (611 to 8,457) | `merge.greedy_nmm_postprocess.*` | P |
| The same, array function | 27×–67× from 1,000 synthetic boxes; real sets 13× (210), 20×–46× | `merge.greedy_nmm_postprocess.*` | P |
| Greedy NMM grouping alone | 3.2×–25× synthetic, 3.1×–20× real | `merge.greedy_nmm_kernel.*` | K |
| NMS vs SAHI numba | kernel 1.9×–15× synthetic, 2.1×–10× real; drop-in class 1.5×–9.5×, 1.8×–5.4× | `merge.nms_kernel.*`, `merge.nms_postprocess.*` | K, P |
| Class-agnostic NMS vs powerboxes | 2.2×–6.8× from 1,000 synthetic boxes, 1.03× on 210 real boxes, 1.7×–3.0× from 611; powerboxes vs SAHI numba 1.3×–35× | `merge.nms_kernel.*` | K |
| Tiled detection with SAHI, arrays, imgsz 640 batch 8 | 1.30× densest image, 1.41× 2×2 mosaic, 1.33× 4×4 mosaic; 1.05× and 1.11× on sparse images | `tiling.sliced_sahi.imgsz640_bs8` | E |
| The same, drop-in classes | 1.11×–1.16× dense, 1.03×–1.04× sparse | `tiling.sliced_sahi.imgsz640_bs8` | E |
| The same at imgsz 1280 batch 1 (limit) | arrays 1.06×–1.10×, drop-in 1.03× | `tiling.sliced_sahi.imgsz1280_bs1` | E |
| Arrays vs SAHI's `auto` backend | 1.05×–1.45× | both `tiling.sliced_sahi.*` | E |
| supervision's `InferenceSlicer`, its filter replaced | dense (1,097 to 8,279 boxes): NMS 1.12×–1.81×, NMM 1.09×–1.24×; sparse 1.01×–1.04× | `tiling.inference_slicer.supervision` | E |
| supervision's `with_nms` / `with_nmm` alone, 500 to 20,000 synthetic boxes | 8.5×–488× / 9.7×–105× | `merge.supervision_filters.synthetic` | P |
| Cutting tiles is not where the time goes | 0.13–0.46 ms per image (1080p to 8K); SAHI layout 1.3×–2.1× vs `slice_image` | `tiling.tile_grid_crop.synthetic` | P |

### Oriented boxes

| Claim | v0.25 number | Benchmark | Level |
| --- | --- | --- | --- |
| Grouping vs supervision | NMS 9.8×–1,920×, NMM 2.5×–1,120× (1 to 2,989 boxes) | `obb.kernel.dota` | K |
| `with_nms`, `with_nmm` | 465×–1,330×, 268×–431× on six val images (1,374 to 2,989 boxes); 2.2×–447×, 0.79×–140× on DOTA8 tiles and mosaics (0.79× is one box) | `obb.postprocess.dota` | P |
| `InferenceSlicer(NONE)` + `with_nms` / `with_nmm` | four dense val images 5.9×–24× / 4.2×–11×; images with 189 and 363 tiles 1.4×–1.7× / 1.4×–1.8×; DOTA8 1.0×–1.9× / 1.0×–1.6× (one 295-box tile 4.4× / 2.3×) | `obb.e2e.dota` | E |

### Soft-NMS and fusion

| Claim | v0.25 number | Benchmark | Level |
| --- | --- | --- | --- |
| `fastpipo.ensemble_boxes` vs ensemble-boxes, 500 to 20,000 boxes | WBF 8.9×–22×, soft-NMS 9.6×–21×, NMS 1.9×–23×, NMW 21×–905× (the reference is quadratic), experimental WBF 3.9×–30× | `fusion.hbb.postprocess.ensemble_boxes` | P |
| supervision's soft-NMS and WBF | 19×–139×, 15×–43× | `fusion.hbb.postprocess.supervision` | P |
| supervision's `with_fusion`, with and without `sources` | 1,000 and 5,000 boxes 19×–39×; 200 and 1,000 oriented boxes 76×–235×; 50 and 200 masks 1.9×–4.2× dense, 6.4×–19× compact | `fusion.with_fusion.synthetic` | P |
| Three-pass TTA on dense VisDrone images | 1.16×–1.31× | `fusion.hbb.e2e.tta` | E |
| `InferenceSlicer(NONE)` + `with_soft_nms` / WBF | 1.4×–3.1× / 1.3×–1.7× | `fusion.hbb.e2e.slicer` | E |
| Rotated / quadrangle WBF, 1,000 to 10,000 boxes | 16×–63× / 81×–220× | `fusion.oriented.postprocess.wbf` | P |
| Oriented `with_soft_nms` | 273×–747× (kernel 613×–1,030×) | `fusion.oriented.postprocess.soft_nms`, `fusion.oriented.kernel.soft_nms` | P, K |
| Three-pass TTA on DOTA, rotated / quadrangle | 1.7×–4.0× / 2.8×–10×; 1.05× / 1.12× on one image with 276 boxes | `fusion.oriented.e2e.tta` | E |
| Oriented `InferenceSlicer(NONE)` + `with_soft_nms` | 1.4×–25× | `fusion.oriented.e2e.slicer` | E |
| 3D / 1D WBF, 1,000 to 10,000 boxes | drop-in 53×–577× / 41×–208×; native 57×–584× / 45×–199× | `fusion.nd.postprocess.wbf` | P |
| 1D end to end: ActionFormer on THUMOS14, 12,000 candidates | 4.2×–6.3× | `fusion.nd.e2e.thumos14` | E |
| 3D end to end: MONAI lung nodule detector on a LUNA16 scan, flip TTA (limit) | 1.00×: inference takes 158 s; the fusion alone (324 and 1,200 boxes) drop-in 20× and 148×, native 30× and 163× | `fusion.nd.e2e.luna16` | E |

### Preprocessing, masks, pose, Ultralytics tiling

| Claim | v0.25 number | Benchmark | Level |
| --- | --- | --- | --- |
| `Preprocessor` vs the NumPy chain | kernel 7.7×–17× (uint8 to float32; other types to 35×), full call 2.4×–8.7×; vs `cv2.dnn.blobFromImages` 1.2×–1.8× | `preprocess.kernel.synthetic`, `preprocess.full.synthetic` | K, P |
| `resize_masks(output="crop")` vs the dense decode, small masks | 5.7×–21× | `masks.window.synthetic` | K |
| Masks with SAHI's drop-in (limit) | 0.98×–1.05× | `masks.postprocess.sahi_dropin` | P |
| Mask `with_nmm` after `InferenceSlicer(NONE)` (limit) | end to end 1.09× dense, 1.03× compact; the merge alone 2.5× dense, 1.8×–2.0× compact | `masks.e2e.inference_slicer` | E |
| Top-down pose, from 8 boxes | `decode_simcc` 2.2×–2.9×, `decode_vitpose` 2.0×–2.3× (rtmlib rule) and 14×–22× (transformers rule), RTMO 5.4×–8.2×; at one box 1.06×, 1.18×, 4.1× | `top_down.full.synthetic` | P |
| Crop and normalize | 1.8×–4.7× vs rtmlib, 8.5×–21× vs transformers | `top_down.full.synthetic` | P |
| `gaussian_reflect`, `row_argmax` | 6.3×–6.4× vs scipy, 1.8×–2.5× vs NumPy | `top_down.kernel.synthetic` | K |
| The merge in Ultralytics' `predict` (limit) | 0.98×–1.00×; its own merge takes 3 to 4 ms of 0.62 to 1.56 s | `ultralytics.e2e.mosaic` | E |
| Ultralytics' merge on arrays | 5.8×–53× on synthetic scenes | `ultralytics.postprocess.synthetic` | P |
| Seam survivors under OKS | a count, not a time | `keypoints.seam.synthetic` | |

### Threads

4 threads against 1 (`docs/guide/threads.md`): 20,000 boxes 2.0×–2.5× (greedy NMM and NMS on arrays), 1.1×–1.8× (the SAHI
drop-in classes), 1.8×–2.4× (WBF, NMW) and 1.3×–1.8× (soft-NMS); 1D fusion of 12,000 candidates 1.4×–1.8×; mask crop
windows 1.1×–2.0×; dense masks 2.2× (`with_nmm`) and 1.7×–2.7× (`with_fusion`); `gaussian_reflect` 2.1×–2.7×. Below the size
thresholds 0.91×–1.09×, which is noise (both counts run the same code), end to end 0.97×–1.09×.
