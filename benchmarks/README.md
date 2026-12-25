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

Thread counts (v0.21): every variant of a case is first timed with FastPiPo at 1 thread (`stats`, the rows earlier runs
have), then every FastPiPo variant again at a second thread count (`stats_default_threads`, with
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

## History

Before v0.17 the benchmarks were separate scripts (`benchmarks/python/`) with their results under `benchmarks/results/<version>/`.
v0.17 rebuilt the suite by feature and removed the old results and scripts; they are in the git history at commit `4feadc5`
(`git show 4feadc5:benchmarks/results/v0.3/README.md`). Those runs used SAHI 0.14.1, supervision 0.32.3, ensemble-boxes
1.0.11 and Ultralytics 8.4.222 on one shared GPU server. Since v0.19 every current number in
the README, `docs/` and the product description comes from the committed full run `benchmarks/results/v0.19/` (page:
`docs/benchmarks.md`); older CHANGELOG entries and decision rows keep their numbers as records. v0.20 reran the
benchmarks whose code it changed into `benchmarks/results/v0.20/`; the page renders that run and v0.19 together. v0.21
reran every benchmark but `fusion.nd.e2e.luna16` into `benchmarks/results/v0.21/` at 1 thread and at 8 threads; the page renders v0.21, v0.20 and v0.19.
Since v0.18 the benchmarks run on SAHI 0.14.2, supervision 0.33.1 (its module layout: `supervision.detection.overlap`), Ultralytics 8.4.231 and transformers 5.27.0, with torch 2.11.0 and torchvision 0.26.0 kept for the measuring machine's driver (the goldens run on torch 2.15.0; no benchmark compares a FastPiPo result with torch). The two supervision soft-NMS kernel benchmarks compare FastPiPo's re-selecting loop with supervision 0.33's `_soft_nms_decay_from_iou_matrix`.

## The port compared with the old measurements (9 Dec 2026)

Before the old scripts and results were removed, at least one benchmark of every suite file was run in full mode on the
machine that made the old numbers (torch 2.11.0, shared, load average about 2) and its
ratios compared with the old JSON (one old run each, so a ratio within 25% counts as consistent). The comparison is a record,
not a gate. 62 of 65 ratios are within 25%; 3 are not.

- **`tiling.inference_slicer.supervision`, NMS on the 2x2 mosaic (and the densest image at batch 1):** supervision's own NMS
  filter took 1.4 s on the 2,861 boxes of the mosaic on 9 Dec against 0.38 s on 1 Dec, while FastPiPo's call (263 ms against
  262 ms) and supervision's NMM filter (184 against 190 ms) did not change; the filter alone, run in a fresh process on the
  captured boxes, takes the same 1.4 to 1.6 s, and a single-thread run (`OMP_NUM_THREADS=1`) does not change it. The ratio
  moved because the reference got slower on this machine (`box_non_max_suppression` is a NumPy loop over an N x N matrix;
  the cause was not found), not because the port measures something else. The page shows the ratio of the run it renders.
- **Defects the comparison caught in the port** (fixed before this version): `masks.window.synthetic` first used a mask
  generator that did not match the old one (25x became 1.05x), and `--param` overrides of list parameters (`sizes=1000`) were
  not kept as lists, which made four runs fail.
- Equality checks passed in every run (`equal`; `ambiguous:610` for the dense 3D setting, whose fp16 scores tie, as before).

| benchmark | case | old ratio | new ratio | change | consistent (within 25%) |
| --- | --- | ---: | ---: | ---: | --- |
| merge.greedy_nmm_postprocess | seam_2000 adapter vs SAHI numba | 6.47x | 6.29x | -3% | yes |
| merge.greedy_nmm_postprocess | seam_2000 array vs SAHI numba | 36.33x | 30.57x | -16% | yes |
| merge.greedy_nmm_postprocess | seam_20000 adapter vs SAHI numba | 10.99x | 10.23x | -7% | yes |
| merge.greedy_nmm_postprocess | seam_20000 array vs SAHI numba | 65.56x | 60.17x | -8% | yes |
| merge.greedy_nmm_postprocess | uniform_2000 adapter vs SAHI numba | 8.38x | 7.63x | -9% | yes |
| merge.greedy_nmm_postprocess | uniform_2000 array vs SAHI numba | 48.01x | 39.90x | -17% | yes |
| merge.greedy_nmm_postprocess | uniform_20000 adapter vs SAHI numba | 12.49x | 11.58x | -7% | yes |
| merge.greedy_nmm_postprocess | uniform_20000 array vs SAHI numba | 78.49x | 71.69x | -9% | yes |
| tiling.sliced_sahi.imgsz640_bs8 | 0000295_02000_d_0000031 array-native vs numba | 1.66x | 1.55x | -7% | yes |
| tiling.sliced_sahi.imgsz640_bs8 | 0000295_02000_d_0000031 drop-in vs numba | 1.31x | 1.26x | -4% | yes |
| tiling.sliced_sahi.imgsz640_bs8 | visdrone_mosaic_2x2 array-native vs numba | 1.51x | 1.49x | -1% | yes |
| tiling.sliced_sahi.imgsz640_bs8 | visdrone_mosaic_2x2 drop-in vs numba | 1.23x | 1.21x | -2% | yes |
| tiling.inference_slicer.supervision | 0000295_02000_d_0000031 nms_iou_b1 | 1.45x | 1.85x | +27% | NO |
| tiling.inference_slicer.supervision | 0000295_02000_d_0000031 nms_iou_b8 | 1.98x | 2.36x | +19% | yes |
| tiling.inference_slicer.supervision | 0000295_02000_d_0000031 nmm_ios_b1 | 1.75x | 1.75x | +0% | yes |
| tiling.inference_slicer.supervision | 0000295_02000_d_0000031 nmm_ios_b8 | 2.72x | 2.19x | -20% | yes |
| tiling.inference_slicer.supervision | visdrone_mosaic_2x2 nms_iou_b1 | 2.46x | 6.41x | +161% | NO |
| tiling.inference_slicer.supervision | visdrone_mosaic_2x2 nms_iou_b8 | 4.22x | 13.70x | +225% | NO |
| tiling.inference_slicer.supervision | visdrone_mosaic_2x2 nmm_ios_b1 | 1.70x | 1.70x | -0% | yes |
| tiling.inference_slicer.supervision | visdrone_mosaic_2x2 nmm_ios_b8 | 2.61x | 2.55x | -2% | yes |
| obb.postprocess.dota | val_P0897 with_nms | 1177.81x | 1200.31x | +2% | yes |
| obb.postprocess.dota | val_P0897 with_nmm | 34.57x | 36.96x | +7% | yes |
| obb.postprocess.dota | val_P1478 with_nms | 491.96x | 514.82x | +5% | yes |
| obb.postprocess.dota | val_P1478 with_nmm | 27.80x | 28.77x | +3% | yes |
| obb.postprocess.dota | val_P0706 with_nms | 1260.75x | 1186.68x | -6% | yes |
| obb.postprocess.dota | val_P0706 with_nmm | 31.37x | 33.08x | +5% | yes |
| fusion.hbb.postprocess.ensemble_boxes | wbf 498 boxes | 5.11x | 4.94x | -3% | yes |
| fusion.hbb.postprocess.ensemble_boxes | nmw 498 boxes | 10.67x | 11.55x | +8% | yes |
| fusion.hbb.postprocess.ensemble_boxes | soft_nms 498 boxes | 14.18x | 14.77x | +4% | yes |
| fusion.hbb.postprocess.ensemble_boxes | nms 498 boxes | 1.59x | 1.53x | -3% | yes |
| fusion.hbb.postprocess.ensemble_boxes | wbf_experimental 498 boxes | 1.61x | 1.82x | +13% | yes |
| fusion.hbb.postprocess.ensemble_boxes | wbf 1998 boxes | 11.30x | 10.97x | -3% | yes |
| fusion.hbb.postprocess.ensemble_boxes | nmw 1998 boxes | 71.60x | 71.68x | +0% | yes |
| fusion.hbb.postprocess.ensemble_boxes | soft_nms 1998 boxes | 19.18x | 18.58x | -3% | yes |
| fusion.hbb.postprocess.ensemble_boxes | nms 1998 boxes | 2.84x | 2.75x | -3% | yes |
| fusion.hbb.postprocess.ensemble_boxes | wbf_experimental 1998 boxes | 3.44x | 4.29x | +25% | yes |
| fusion.oriented.postprocess.wbf | rotated 999 | 9.09x | 9.09x | -0% | yes |
| fusion.oriented.postprocess.wbf | quadrangle 999 | 20.52x | 20.14x | -2% | yes |
| fusion.nd.postprocess.wbf | 3d 999 drop-in | 20.45x | 20.53x | +0% | yes |
| fusion.nd.postprocess.wbf | 3d 999 native | 25.38x | 24.55x | -3% | yes |
| fusion.nd.postprocess.wbf | 1d 999 drop-in | 30.92x | 29.41x | -5% | yes |
| fusion.nd.postprocess.wbf | 1d 999 native | 41.05x | 40.70x | -1% | yes |
| fusion.nd.e2e.thumos14 | video_test_0000007 e2e drop-in | 9.29x | 9.35x | +1% | yes |
| fusion.nd.e2e.thumos14 | video_test_0000188 e2e drop-in | 8.93x | 8.97x | +1% | yes |
| preprocess.full.synthetic | letterbox640/1080x1920/b1 | 4.68x | 4.76x | +2% | yes |
| preprocess.full.synthetic | shorter800_max1333/1080x1920/b1 | 4.99x | 4.79x | -4% | yes |
| preprocess.full.synthetic | resizecrop256_224/1080x1920/b1 | 2.96x | 2.98x | +1% | yes |
| preprocess.full.synthetic | letterbox640/1080x1920/b8 | 6.26x | 5.16x | -17% | yes |
| preprocess.full.synthetic | shorter800_max1333/1080x1920/b8 | 5.40x | 5.27x | -2% | yes |
| preprocess.full.synthetic | resizecrop256_224/1080x1920/b8 | 3.95x | 3.89x | -2% | yes |
| masks.window.synthetic | 100 maps 160x160 -> 1080x1920 bilinear | 25.53x | 25.68x | +1% | yes |
| masks.window.synthetic | 100 maps 160x160 -> 1080x1920 nearest | 27.83x | 28.24x | +1% | yes |
| masks.window.synthetic | 20 maps 160x160 -> 2160x3840 bilinear | 40.65x | 39.81x | -2% | yes |
| masks.window.synthetic | 20 maps 160x160 -> 2160x3840 nearest | 44.32x | 44.39x | +0% | yes |
| masks.window.synthetic | 300 maps 80x80 -> 1080x1920 bilinear | 37.02x | 38.96x | +5% | yes |
| masks.window.synthetic | 300 maps 80x80 -> 1080x1920 nearest | 46.45x | 45.54x | -2% | yes |
| top_down.kernel.synthetic | row_argmax 136 rows x 384 | 1.39x | 1.32x | -5% | yes |
| top_down.kernel.synthetic | row_argmax 4256 rows x 384 | 1.38x | 1.39x | +1% | yes |
| top_down.kernel.synthetic | gaussian_reflect 136 maps 64x48, radius 5 | 4.02x | 4.06x | +1% | yes |
| top_down.kernel.synthetic | gaussian_reflect 1064 maps 64x48, radius 5 | 3.90x | 4.03x | +3% | yes |
| top_down.kernel.synthetic | rtmlib_nms N=2000 | 7.29x | 7.04x | -3% | yes |
| top_down.kernel.synthetic | rtmlib_nms N=8400 | 2.91x | 2.86x | -2% | yes |
| ultralytics.e2e.mosaic | 2x2 mosaic 3840x2160 device=cuda:0 | 0.99x | 0.99x | -0% | yes |
| keypoints.seam.synthetic | 100 people | tally | tally | - | identical counts |
| keypoints.seam.synthetic | 400 people | tally | tally | - | identical counts |

## Claims and where they are measured

Every speed number the README, `CHANGELOG.md` or the product description state, the benchmark that reproduces it, and the
limit rows that bound it. Line numbers refer to commit `4feadc5`. A claim without a benchmark is a gap to close, not a
number to delete. The column "Old result" is the pre-v0.17 source; the v0.19 number of each claim is in the next table.

### v0.19 numbers (run `benchmarks/results/v0.19/`, 10 and 11 Dec 2026)

| # | Old number | v0.19 number | Benchmark |
| --- | --- | --- | --- |
| 1 | 5.5×–16.5× | 5.3×–18× (1,000 to 20,000 boxes; 3.95× on the 210-box real set) | `merge.greedy_nmm_postprocess.synthetic`, `merge.greedy_nmm_postprocess.real` |
| 2 | 1.66×, 1.51×, 1.11–1.18× | 1.72×, 1.53×, 1.12×–1.43× | `tiling.sliced_sahi.imgsz640_bs8` |
| 3 | 1.16–1.22× | 1.17×–1.22× | `tiling.sliced_sahi.imgsz1280_bs1` |
| 4 | 1.06–1.31× | 1.06×–1.35× | both `tiling.sliced_sahi.*` |
| 5 | (vs auto) | array path 1.18×–1.90× vs SAHI auto | both `tiling.sliced_sahi.*` |
| 6 | 1.5–4.2×, 8.3×, 1.01–1.47× | 1.45×–6× dense, NMS on the 4×4 mosaic 7.9×–18×, 1.02×–1.52× sparse (supervision 0.33.1 only: 0.34 made its own box NMS and NMM much faster, so these are too high for it; to be measured again) | `tiling.inference_slicer.supervision` |
| 7 | 1.3×–6× vs powerboxes from 1,000 | 1.2×–6.3× from 1,000 boxes; powerboxes faster below (0.43×–0.92× on 210 to 611 boxes); powerboxes vs SAHI numba 1.3×–34× | `merge.nms_kernel.synthetic`, `merge.nms_kernel.real` |
| 8 | 0.1–0.3 ms | 0.13–0.42 ms (1080p to 8K) | `tiling.tile_grid_crop.synthetic` |
| 9 | 0.07–0.5 ms, 2–4% | not restated (history: CHANGELOG 0.1.0) | `merge.greedy_nmm_postprocess.real` |
| 10 | ≤ 1.5% | not measured; kept with its date (step 0, 30 Nov 2026) | not ported |
| 11 | 27×–1,720× | 2.9×–1,800× (1 to 2,989 boxes; 2.9× is NMM on the one-box tile) | `obb.kernel.dota` |
| 12 | NMS 247×–1,261×, NMM 16×–41× | NMS 416×–1,132×, NMM 28×–42× on the six val images (1,374 to 2,989 boxes); 1× to 389× on sparse tiles | `obb.postprocess.dota` |
| 13 | 7.7×–37.8× / 4.7×–11.2×; 1.5×–2.0×; 1.0×–1.3× | NMS 8.3×–43×, NMM 5.1×–12×; 1.5×–2.2×; 1.0×–1.35× (one 295-box tile 7.1× / 3.0×) | `obb.e2e.dota` |
| 14 | WBF 5–20×, soft-NMS 8.5–19×, NMS 1.6–4×, NMW 11–680×, exp. 1.6–10× | 4.7×–20×, 8.4×–19×, 1.4×–3.8×, 11×–790×, 1.6×–10.5× | `fusion.hbb.postprocess.ensemble_boxes` |
| 15 | soft-NMS 10–131×, WBF 34–86× | soft-NMS 16×–143× (supervision 0.33 rule; 20,000 boxes skipped, reference over 60 s), WBF 13×–57× | `fusion.hbb.postprocess.supervision` |
| 16 | 1.2–1.45× | 1.21×–1.39× | `fusion.hbb.e2e.tta` |
| 17 | 1.4–4.8×, 2.7–5.3× | soft-NMS 2.0×–6.9×, WBF 1.7×–2.9× | `fusion.hbb.e2e.slicer` |
| 18 | 9–36×, 20–64× | 9.3×–36×, 20×–63× | `fusion.oriented.postprocess.wbf` |
| 19 | 310–690× | 244×–548× (postprocess; kernel 492×–842×) | `fusion.oriented.postprocess.soft_nms`, `fusion.oriented.kernel.soft_nms` |
| 20 | 1.9–4.2×, 3.0–10.5×; 1.0/1.1× | 1.9×–4.4×, 3.2×–10.8×; 1.04×/1.12× | `fusion.oriented.e2e.tta` |
| 21 | 1.5–36× | 1.6×–42× | `fusion.oriented.e2e.slicer` |
| 22 | 20–246× / 31–193×; native 25–212× / 41–185× | 21×–263× / 31×–211×; native 26×–230× / 41×–201× | `fusion.nd.postprocess.wbf` |
| 23 | 7.9–9.4× | 7.7×–10× | `fusion.nd.e2e.thumos14` |
| 24 | no gain; 358–442 ms | 0.99×–1.04×, fusion 5–23 ms of 8–34 s; dense: reference 394–461 ms, 1.01×–1.06× | `fusion.nd.e2e.luna16` |
| 25 | kernel 10–23×, full 2.6–7.9×, blob 1.3–2.1× | kernel 10×–20×, full 2.5×–10.8×, vs `blobFromImages` 1.39×–1.95× | `preprocess.kernel.synthetic`, `preprocess.full.synthetic` |
| 26 | 25–46× | 32×–49× | `masks.window.synthetic` |
| 27 | 1.05×; equal | 1.03×–1.04×; compact slicer 0.98×–1.03× (1.25× without compact masks) | `masks.postprocess.sahi_dropin`, `masks.e2e.inference_slicer` |
| 28 | 0.9–1.1×, 2.0–2.7×, 3–7×, 1.8–2.8× / 5–7× | 0.91×–1.11×, 2.0×–2.75×, 4.4×–8.0×, 1.8×–3.1× / 5.4×–8.8× | `top_down.full.synthetic` |
| 29 | 4× | 4.2×–4.3× | `top_down.kernel.synthetic` |
| 30 | 2–40 ms of 0.36–3.5 s, 0.97–1.02× | 2–3 ms of 0.35–0.84 s (GPU), 0.98×–0.99× | `ultralytics.e2e.mosaic` |
| 31 | 30–65× (1.6 vs 94 ms) | 2.4×–3.9× (1.8 vs 4.9 ms at 1,625 rows): Ultralytics 8.4.231's merge is faster than 8.4.222's | `ultralytics.postprocess.synthetic` |
| 32 | counts | counts, unchecked by design | `keypoints.seam.synthetic` |

### v0.20 numbers (run `benchmarks/results/v0.20/`, 11 Dec 2026)

v0.20 reran the benchmarks whose code it changed (the other claims keep their v0.19 number above). The page renders both
runs.

| # | v0.19 number | v0.20 number | Benchmark |
| --- | --- | --- | --- |
| 1 | 5.3×–18× (3.95× on the 210-box real set) | synthetic not rerun; real sets 5.9×–13× (210 to 8,457 boxes) | `merge.greedy_nmm_postprocess.real` |
| 2 | 1.72×, 1.53×, 1.12×–1.43× | 1.68×, 1.54×, 1.11×–1.41× | `tiling.sliced_sahi.imgsz640_bs8` |
| 3 | 1.17×–1.22× | 1.16×–1.21× | `tiling.sliced_sahi.imgsz1280_bs1` |
| 4 | 1.06×–1.35× | 1.06×–1.32× | both `tiling.sliced_sahi.*` |
| 5 | array path 1.18×–1.90× vs SAHI auto | 1.18×–1.83× | both `tiling.sliced_sahi.*` |
| 7 | powerboxes faster below 1,000 boxes (0.43×–0.92× on 210 to 611) | powerboxes faster on the 210-box set only (0.93×); FastPiPo 1.6×–2.8× from 611 real boxes; class-agnostic vs SAHI numba 1.38× at 210 (was 0.68×) | `merge.nms_kernel.real` |
| 8 | 0.13–0.42 ms | 0.10–0.37 ms (SAHI layout 1.3×–2.0× vs `slice_image`) | `tiling.tile_grid_crop.synthetic` |
| 18 | 9.3×–36×, 20×–63× | 15×–64×, 71×–208× | `fusion.oriented.postprocess.wbf` |
| 20 | 1.9×–4.4×, 3.2×–10.8×; 1.04×/1.12× | 1.9×–4.8×, 3.2×–12.4×; 1.04×/1.14×; fusion alone on P0897 51 → 22 ms (rotated), 55 → 15 ms (quadrangle) | `fusion.oriented.e2e.tta` |
| 27 | compact slicer 0.98×–1.03× (1.25× without compact masks) | 0.98×–1.0× (1.19× without; `with_nmm` alone 9.6×, 199 → 62 ms) | `masks.e2e.inference_slicer` (busy at the end: the load came from the run itself, see `docs/decisions.md`) |
| 28 | `decode_simcc` 0.91×–1.11×, transformers ViTPose 2.0×–2.75×, RTMO 4.4×–8.0×, input path 1.8×–3.1× / 5.4×–8.8× | `decode_simcc` 2.0×–2.6× from 8 boxes (1.07× at one), rtmlib ViTPose 2.1×–2.3× from 8 boxes (1.2× at one), transformers ViTPose 2.5×–4.4×, RTMO 5.1×–9.9×, input path 1.8×–2.9× / 7.0×–11× | `top_down.full.synthetic` |
| 29 | `gaussian_reflect` 4.2×–4.3× | the same; `row_argmax` 1.5×–2.4× vs NumPy (was 1.4×) | `top_down.kernel.synthetic` |
| new | | the fixed cost of a call at N = 10: `fpp.sahi.nms` 0.24 → 0.10 ms, `fpp.nms` 0.18 → 0.12 ms | `overhead.call.synthetic` |

### v0.21 numbers (run `benchmarks/results/v0.21/`, 13 Dec 2026)

v0.21 reran every benchmark except `fusion.nd.e2e.luna16` (MONAI 3D: inference takes 8 to 34 s, no thread count can
change the result) with every FastPiPo row at 1 thread and at 8 threads (the default of the measured commit; 0.21.0 ships with 1), the two run back to back after the
same calls. The claims above keep their v0.19 and v0.20 numbers; the 1-thread rows of this run are close to them (SAHI
array path at imgsz 640, batch 8: 1.77× on the densest image and 1.58× on the 2×2 mosaic, against 1.68× and 1.54×). The
thread claims (`docs/guide/threads.md`, CHANGELOG 0.21.0):

| Claim | 8 threads vs 1 | Benchmark |
| --- | --- | --- |
| Mask crop windows, 100 to 300 masks at 1080×1920 | 1.47×–1.84× | `masks.window.synthetic` |
| Mask crop windows, 20 masks at 2160×3840 (after a 0.4 s reference call) | 0.63×–0.69× | `masks.window.synthetic` |
| Mask `with_nmm` after `InferenceSlicer(NONE)`, dense masks | 1.59× | `masks.e2e.inference_slicer` (busy at the end, its own load) |
| `gaussian_reflect`, 136 and 1,064 maps; transformers-rule `decode_vitpose`, 8 and 32 boxes | 2.07×–2.6×; 1.59×–2.07× | `top_down.kernel.synthetic`, `top_down.full.synthetic` |
| ensemble-boxes NMS / soft-NMS / NMW kernels at 20,000 boxes | 1.61×–1.64× / 1.20×–1.57× / 1.13×–1.43× | `fusion.hbb.kernel.synthetic` |
| Merging (greedy NMM, NMS) of 20,000 synthetic boxes, half the 8-thread calls right after a slow reference | 0.84×–0.93× | `merge.*.synthetic` |
| Below the size thresholds (12,000 boxes), every real set | 0.93×–1.07× | `merge.*`, `fusion.*`, `obb.*` |
| End to end | 0.90×–1.07× | every `*.e2e.*`, `tiling.sliced_sahi.*`, `tiling.inference_slicer.supervision` |

Missed targets of the v0.21 plan: "at least 2× at the largest size" holds only for `gaussian_reflect` and
transformers-rule `decode_vitpose` at 32 boxes; "no more than 5% slower" fails for the merging rows at 20,000 boxes,
supervision-rule WBF at 20,000 boxes (0.93×–0.94×), the 2160×3840 crop windows, the SAHI mask drop-in on 119 predictions
(0.93×) and the quadrangle TTA of one DOTA image (0.90×); the last two are noise, not threads. For merging the reason is
reproduced outside the harness: after 0.6 s of single-threaded work an 8-thread call wakes its workers on clocked-down
cores (0.83×), back to back it is 2× faster (`docs/decisions.md`, 13 Dec 2026). The crop windows follow a 0.4 s
reference call in the same way, and so does supervision-rule WBF at 20,000 boxes (a probe: 9.1 ms at 8 threads against
19.2 ms at 1 back to back, 21.5 against 20.1 ms after 0.6 s of single-threaded work). The mask drop-in (119 predictions)
and the DOTA image (276 boxes) never start FastPiPo's pool (a probe counts the process's threads before and after the
call at 8 threads: unchanged, while a 20,000-box merge starts its workers), so both counts run the same code; their rows
have 5 and 7 repeats whose spread (43–52 ms, and 600–870 ms of inference) covers the difference (minimums 42.8 against
43.7 ms and 603 against 609 ms).

## Merge and tiling

| # | Claim (where) | Old result (rows) | Old command | Target benchmark | Level | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Greedy NMM postprocess, drop-in vs SAHI numba, N ≥ 1,000: 5.5×–16.5× (README 21, Performance table; product.md "Measured on day 2") | `spike_day2/level12.json`, `v0.1/level12.json` (synthetic and `real_*` sets, IoS 0.5) | `bench_postprocess.py --methods greedy_nmm nms nmm supervision` | `merge.greedy_nmm_postprocess.synthetic`, `merge.greedy_nmm_postprocess.real` (the grouping kernel alone: `merge.greedy_nmm_kernel.synthetic`, `merge.greedy_nmm_kernel.real`) | P and K | |
| 2 | Array-native end to end 1.66× densest image, 1.51× 2×2 mosaic, 1.11–1.18× median-density and 1920×1080, GPU imgsz 640 batch 8 conf 0.1 (README 23 and table; product.md) | `spike_day2/level3_img640_bs8_conf0.1.json` | `bench_end_to_end.py --gate` and `array_native_sliced.py` (via `run_day2.sh`) | `tiling.sliced_sahi.imgsz640_bs8` | E | median-density and 1920×1080 rows |
| 3 | Same, imgsz 1280 batch 1 conf 0.25: 1.16–1.22× (README table, Limits; product.md) | `spike_day2/level3_img1280_bs1_conf0.25.json` | `bench_end_to_end.py` | `tiling.sliced_sahi.imgsz1280_bs1` | E | yes |
| 4 | SAHI drop-in classes only, end to end 1.06–1.31× (README table; product.md) | same two files (`sahi_adapter` variant) | same | same two benchmarks (variant `sahi_adapter`) | E | yes |
| 5 | "vs auto" (SAHI auto backend) as a separate labeled number (tech.md rule) | same files (`sahi_auto` variant) | same | same two benchmarks (variant `sahi_auto`) | E | yes |
| 6 | supervision `InferenceSlicer(NONE)` + `fastpipo.supervision`: 1.5–4.2× dense, 8.3× NMS on the 4×4 mosaic, 1.01–1.47× sparse (README table; product.md; CHANGELOG) | `v0.1/supervision_level3.json` | `bench_supervision.py --with-fastpipo` | `tiling.inference_slicer.supervision` | E | sparse rows |
| 7 | NMS: FastPiPo 1.3×–6× faster than powerboxes `rtree_nms` from 1,000 boxes; powerboxes faster below ~500; powerboxes 3–4× faster than SAHI numba NMS (README Limits; product.md) | `v0.1/level12.json` (`nms` method rows) | `bench_postprocess.py --methods nms` | `merge.nms_kernel.synthetic` and `merge.nms_postprocess.synthetic` (variants: SAHI numba, powerboxes, torchvision `batched_nms` labeled a different algorithm) | P | yes |
| 8 | Tile cutting 0.1–0.3 ms per image, "not where the time goes" (README 164) | `v0.2/tiling.json` | `bench_tiling.py` | `tiling.tile_grid_crop.synthetic` | P | |
| 9 | Phase 2 cost: 0.07–0.5 ms more per `merge_tiles` call, 2–4% for the drop-in (CHANGELOG 560) | `v0.1/level12.json` (first run section of `v0.1/README.md`; `real_*` sets) | `bench_postprocess.py` | covered by `merge.greedy_nmm_postprocess.real` (the `merge_tiles` call against `core` only) | P | |
| 10 | CPU: post-processing ≤ 1.5% of total time (README Limits; product.md) | `step0/*_cpu8.json` | `step0_end_to_end.py` (CPU) | **not ported** (step 0 time share; the statement is the rule "do not pitch CPU speed"); the README sentence stays with a pre-v0.17 note | E | yes |

## Oriented boxes (v0.3)

| # | Claim | Old result | Old command | Target benchmark | Level | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| 11 | Core grouping vs supervision's 27×–1,720×, 6 to 2,989 raw boxes (README OBB table) | `v0.3/obb.json` | `bench_obb.py --repeats 11 --e2e-repeats 7` | `obb.kernel.dota` | K | |
| 12 | `with_nms` 247×–1,261×, `with_nmm` 16×–41× (README OBB table) | `v0.3/obb.json` | same | `obb.postprocess.dota` | P | |
| 13 | End to end NMS 7.7×–37.8×, NMM 4.7×–11.2× on 4 dense DOTA-v1.0 val images; 1.5×–2.0× on 2 images with 189 and 363 tiles; 1.0×–1.3× on sparse DOTA8 (README; product.md) | `v0.3/obb.json` | same | `obb.e2e.dota`, `obb.e2e.dota`, `obb.e2e.dota` | E | many-tiles and sparse rows |

## Soft-NMS and fusion (v0.4–v0.6)

| # | Claim | Old result | Old command | Target benchmark | Level | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| 14 | `fastpipo.ensemble_boxes` WBF 5–20×, soft-NMS 8.5–19×, NMS 1.6–4×, NMW 11×–680×, experimental WBF 1.6–10× (README 25, table; product.md; CHANGELOG) | `v0.4/v0_4.json` | `bench_v0_4.py --repeats 11 --e2e-repeats 7` | `fusion.hbb.postprocess.ensemble_boxes` (K rows in `fusion.hbb.kernel.synthetic`) | P, K | NMW "reference is quadratic" |
| 15 | supervision soft-NMS 10×–131×, WBF 34×–86× array functions (README table) | same | same | `fusion.hbb.postprocess.supervision` | P | several-minutes note at 20,000 boxes |
| 16 | TTA end to end 1.2×–1.45× (README 27 and table; product.md) | same | same | `fusion.hbb.e2e.tta` | E | yes ("small unless boxes are many") |
| 17 | `InferenceSlicer(NONE)` + `with_soft_nms` 1.4×–4.8×, + WBF 2.7×–5.3× (README table; product.md) | same | same | `fusion.hbb.e2e.slicer`, `fusion.hbb.e2e.slicer` | E | |
| 18 | Rotated WBF 9×–36×, quadrangle 20×–64×, 1,000–10,000 boxes (README 29, v0.5 table) | `v0.5/v0_5.json` | `bench_v0_5.py` | `fusion.oriented.postprocess.wbf`, `fusion.oriented.postprocess.wbf` | P | |
| 19 | Oriented `with_soft_nms` 310×–690× vs supervision's (README 30) | same | same | `fusion.oriented.postprocess.soft_nms` | P | |
| 20 | TTA end to end on dense DOTA: rotated 1.9×–4.2×, quadrangle 3.0×–10.5×; one large image with 276 boxes 1.0×/1.1× (README v0.5 table; product.md) | same | same | `fusion.oriented.e2e.tta`, `fusion.oriented.e2e.tta` | E | the 276-box image |
| 21 | Oriented `InferenceSlicer(NONE)` + `with_soft_nms` 1.5×–36× (1.5–2× where slicer inference takes 0.9–1.6 s) (README v0.5 table) | same | same | `fusion.oriented.e2e.slicer` | E | slow-inference rows |
| 22 | 3D / 1D WBF drop-in 20×–246× / 31×–193×; native 25×–212× / 41×–185× (README v0.6 table; product.md) | `v0.6/v0_6.json` | `bench_v0_6.py --skip-e2e` (synthetic) | `fusion.nd.postprocess.wbf` | P | |
| 23 | 1D end to end: ActionFormer on THUMOS14, 12,000 candidates, 7.9×–9.4× (README; product.md) | same | `bench_v0_6.py --only 1d --actionformer <clone>` | `fusion.nd.e2e.thumos14` | E | |
| 24 | 3D end to end: MONAI lung nodule on LUNA16 flip TTA, no measurable gain (fusion 5–21 ms of 8–34 s); dense setting 1,200 boxes: reference fusion 358–442 ms, ≤ a few percent (README; product.md) | same | `bench_v0_6.py --only 3d` | `fusion.nd.e2e.luna16` (bundle and dense settings) | E | yes (headline limit) |

## Preprocessing, masks, pose, Ultralytics tiling

| # | Claim | Old result | Old command | Target benchmark | Level | Limit |
| --- | --- | --- | --- | --- | --- | --- |
| 25 | Preprocessor: kernel 10×–23×, full call 2.6×–7.9× vs the NumPy chain, 1.3×–2.1× vs `cv2.dnn.blobFromImages` (README 35; CHANGELOG 361) | `v0.7/preprocess.json` | `bench_preprocess.py` | `preprocess.kernel.synthetic`, `preprocess.full.synthetic` | K, P | `ResizeCrop(256, 224)` 0.93×–1.05× rows (keep) |
| 26 | `resize_masks(output="crop")` 25×–46× faster than dense decode on small masks (README 370; CHANGELOG 142) | `v0.12/masks_window.json` | `bench_masks.py --part window` | `masks.window.synthetic` | K | |
| 27 | Mask SAHI drop-in about 1.05×; slicer with `compact_masks=True` end to end equal (README 404) | `v0.8/masks_e2e*.json` | `bench_masks.py --part e2e` | `masks.postprocess.sahi_dropin` and `masks.e2e.inference_slicer` | E | yes |
| 28 | Top-down pose: `decode_simcc` on par with rtmlib (0.9–1.1×); transformers ViTPose rule 2.0–2.7×; RTMO NMS and decode 3–7×; crop and normalize 1.8–2.8× vs rtmlib, 5–7× vs transformers (README 538; CHANGELOG 36–45) | `v0.15/top_down.json` | `bench_top_down.py` | `top_down.full.synthetic`, `top_down.kernel.synthetic` | K, P | "on par" rows |
| 29 | Gaussian kernel 4× faster than scipy's (CHANGELOG 45) | `v0.15/top_down.json` (`gaussian_reflect` rows) | same | `top_down.kernel.synthetic` | K | |
| 30 | Ultralytics: merge 2–40 ms of a 0.36–3.5 s `predict`, swapping gave 0.97×–1.02× on VisDrone mosaics (README 559; CHANGELOG 20; product.md) | `v0.16/ultralytics_tiles_mosaic.json`, `_cpu.json` | `bench_ultralytics_tiles.py --part mosaic` | `ultralytics.e2e.mosaic` | E | yes (headline limit) |
| 31 | Ultralytics merge 30–65× faster on synthetic scenes with 12–14% cut boxes: 1.6 ms vs 94 ms at 1,600 rows (README 561) | `v0.16/ultralytics_tiles.json` (`merge` rows) | `bench_ultralytics_tiles.py --part merge` | `ultralytics.postprocess.synthetic` | P | synthetic only |
| 32 | Seam survivors under OKS counted on synthetic skeletons (README 502; CHANGELOG 80) | `v0.14/keypoints.json` (`seam` rows) | `bench_keypoints.py --part seam` | `keypoints.seam.synthetic` | count, not a time | |

## Not ported, with the reason

| What | Where it was | Reason |
| --- | --- | --- |
| AVX2 loops 3.7× (mask resize), 2.0× and 1.6× (pack), 2.2× resize (CHANGELOG 168, 321) | CI log of `bench_simd.py` | stays a tool: `tools/bench_simd.py`, run by the Windows CI job; not part of the suite |
| NMM grid 18.5 ms vs 54.6 ms (CHANGELOG 576) | `v0.1/grid_*.json`, `bench_grid.py` | grid before/after comparison, excluded by design; a changelog entry about v0.1 history |
| Array-native stage breakdown, spike gate rows, step 0 time shares, `conf` 0.001 runs | `array_native_sliced.py --breakdown`, `run_day2.sh`, `step0/` | answered questions, in the decision log |
| `decode` and `keypoints` kernel/full timings | `v0.13/`, `v0.14/` | no user-facing text cites them (README and CHANGELOG state bit-exactness, not speed); not ported; the seam count (row 32) is |
| Reference probes (`probe_*`, `obb_step0.py`, `v0_*_step0.py`) | `benchmarks/python/` | the 14 probes CI ran are tests now (`tests/python/reference/`); the rest are deleted |
