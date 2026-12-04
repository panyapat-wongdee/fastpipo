# v0.6 benchmarks: 3D and 1D weighted box fusion

Question: how much faster are `fastpipo.ensemble_boxes.weighted_boxes_fusion_3d` and `_1d` (and the native `fpp.weighted_boxes_fusion` on `(N, 2, 3)` and `(N, 2)`) than ensemble-boxes 1.0.11, and how much of that reaches the end-to-end time of a real model?

There is no speed gate for v0.6 (decision log, 4 Dec 2026): correctness is the gate. Every timed FastPiPo result was compared with the reference before timing (see "Agreement").

Scripts: `benchmarks/python/bench_v0_6.py`, `summarize_v0_6.py`; data in `v0_6.json` (three runs merged, see "Reproduce"). Probes of the reference rules: `benchmarks/results/v0.6_step0/`.

## What was timed

Median and p95 in ms; the variants of one case are timed interleaved after one warm-up call (so the reference's numba kernel is compiled).

1. **Kernel**: the clustering of one label. Reference: its own loop (`find_matching_box` or `find_matching_line_segment_quickly` plus `get_weighted_box`) on the rows of its prefilter. FastPiPo: the C++ call `_core.eb_fuse_nd` on the same rows.
2. **Full postprocess**: the drop-in function, and the native call, against `ensemble_boxes` on synthetic 3-model lists (`ensemble_3d_lists`, `ensemble_1d_lists`, 1,000 to 10,000 boxes, three classes, coordinates in [0, 1], `iou_thr` 0.55).
3. **End to end**, with public models: inference (including its pre- and post-processing around the model) plus the fusion, every variant running the model again.
   - **3D**: MONAI `lung_nodule_ct_detection` (3D RetinaNet) on LUNA16 fold-0 validation scans (resampled to 0.703 × 0.703 × 1.25 mm as the bundle does, AMP as the bundle does). Test-time augmentation: the original volume and flips along x, y and z (four passes); boxes are mapped back to the unflipped frame and normalized by the volume size; fusion with `iou_thr` 0.3. Two detector settings: the bundle's (`score_thresh` 0.02), and a labeled dense one (`score_thresh` 0.001, every pass keeps the 300 boxes of `detections_per_img`, so 1,200 boxes per scan). Scans are ranked by their raw box count over all 67 validation scans; the three densest per setting are timed (3 repeats each, because one TTA set takes 8 to 35 s).
   - **1D**: ActionFormer (official release, THUMOS14, I3D features, the authors' checkpoint) on the 212 test videos. Its model output is set to the **candidates before its NMS step** (`nms_method: none`, `pre_nms_topk` 2000 per pyramid level as in `thumos_i3d.yaml`); these are fused with `weighted_boxes_fusion_1d` (one model, `iou_thr` 0.5, `skip_box_thr` 0.001) instead of ActionFormer's soft-NMS. Segments are normalized by the video duration. The six videos with the most candidates are timed (all six sit at the cap of 12,000 candidates); 7 repeats.
   - "ActionFormer soft-NMS alone" is the model's own post-processing on the same candidates, timed for scale. It is a different algorithm and not a baseline.
   - The native column clamps the input to [0, 1] and drops zero-size boxes inside the timed call, because the native API uses its input as given and the drop-in's prefilter does both.

## Results

Machine: Intel Xeon Gold 5218 (64 logical CPUs), Quadro RTX 8000 (shared with other users; their processes were on both GPUs during the runs, and the CPU load average was 1 to 5), Linux 5.4, Python 3.12.16, NumPy 2.5.4, numba 0.68.1 (64 threads, not used by the reference's 3D kernel), PyTorch 2.11.0+cu126 (32 threads), MONAI 1.6.2, ITK 5.4.8, ensemble-boxes 1.0.11, FastPiPo 0.6.0. The JSON records the commit of each run (`9454a67`, working tree with the level-3 scripts added afterwards; the timed library code is the same).

### Levels 1 and 2 (synthetic, ensemble-boxes / FastPiPo, median (p95))

| Function | Boxes | Kernel | Drop-in | Native |
| --- | ---: | ---: | ---: | ---: |
| 3D | 999 | 20.5 (20.6) / 0.34 (0.34) = **61×** | 57.0 (58.7) / 2.95 (3.04) = **19×** | 57.0 / 2.37 (2.48) = **24×** |
| 3D | 3,000 | 154.8 (161.5) / 0.80 (0.93) = **194×** | 449.4 (477.4) / 7.24 (7.75) = **62×** | 449.4 / 6.45 (6.84) = **70×** |
| 3D | 9,999 | 1645.6 (1674.7) / 3.07 (3.12) = **537×** | 4766.6 (4780.3) / 25.0 (26.2) = **191×** | 4766.6 / 23.2 (25.4) = **205×** |
| 1D | 999 | 17.7 (18.6) / 0.27 (0.28) = **65×** | 47.3 (48.0) / 1.58 (1.64) = **30×** | 47.3 / 1.22 (1.25) = **39×** |
| 1D | 3,000 | 67.2 (70.0) / 0.60 (0.73) = **111×** | 204.0 (213.7) / 2.95 (3.58) = **69×** | 204.0 / 2.49 (2.73) = **82×** |
| 1D | 9,999 | 498.3 (500.7) / 1.71 (2.01) = **292×** | 1451.3 (1471.0) / 8.48 (20.01) = **171×** | 1451.3 / 7.59 (10.47) = **191×** |

The reference's time grows with the square of the box count (a Python loop that scans every cluster for every box); FastPiPo's grows about linearly, so the ratio grows with the size.

### Level 3a: 3D, MONAI lung nodule detection on LUNA16 fold 0, flip TTA (ms, median (p95))

Bundle setting (`score_thresh` 0.02, 112 to 292 boxes fused):

| Scan | Boxes fused | inference only | + ensemble-boxes | + FastPiPo drop-in | + native | fusion alone, ref / drop-in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| …28903732 | 292 | 33855.8 (34469.8) | 33874.6 (34262.9) | 33941.7 (34068.2) | 33992.6 (34118.9) | 21.0 / 2.01 = **10.4×** |
| …73289517 | 138 | 8267.2 (8728.3) | 8447.6 (8539.9) | 8405.2 (8409.9) | 8288.1 (8312.7) | 6.73 / 1.59 = **4.22×** |
| …48200410 | 112 | 9035.0 (9317.5) | 9204.1 (9439.1) | 9071.0 (9083.2) | 9053.6 (9066.6) | 4.66 / 1.46 = **3.20×** |

Dense setting (`score_thresh` 0.001, 1,200 boxes fused):

| Scan | Boxes fused | inference only | + ensemble-boxes | + FastPiPo drop-in | + native | fusion alone, ref / drop-in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| …28903732 | 1200 | 34511.3 (35267.2) | 35046.3 (35262.5) | 34556.1 (34570.8) | 34550.6 (34658.1) | 369.8 / 5.07 = **73×** |
| …73289517 | 1200 | 9317.9 (9468.0) | 9819.0 (9826.0) | 9312.9 (9321.8) | 9261.8 (9286.9) | 433.1 / 5.05 = **86×** |
| …48200410 | 1200 | 9938.4 (10547.7) | 10548.5 (10682.3) | 10076.4 (10090.8) | 9983.5 (10008.0) | 422.3 / 4.99 = **85×** |

### Level 3b: 1D, ActionFormer on THUMOS14, candidates before its NMS (ms, median (p95))

| Video | Candidates | inference only | + ensemble-boxes | + FastPiPo drop-in | + native | fusion alone, ref / drop-in | ActionFormer soft-NMS alone (different algorithm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| video_test_0000007 | 12000 | 48.6 (48.9) | 544.2 (549.4) | 59.2 (60.0) | 59.4 (59.6) | 496.6 / 10.7 = **46×** | 111.1 (123.3) |
| video_test_0000188 | 12000 | 50.6 (52.5) | 564.6 (577.4) | 62.2 (64.7) | 62.2 (77.1) | 511.7 / 11.7 = **44×** | 81.8 (116.3) |
| video_test_0000355 | 12000 | 52.2 (65.6) | 530.4 (538.5) | 64.4 (68.4) | 63.9 (68.0) | 480.3 / 11.9 = **40×** | 49.9 (50.8) |
| video_test_0000379 | 12000 | 62.2 (69.9) | 590.5 (611.5) | 73.4 (82.9) | 73.2 (79.4) | 524.1 / 11.2 = **47×** | 63.0 (90.9) |
| video_test_0000464 | 12000 | 57.5 (63.5) | 577.9 (602.4) | 68.6 (73.6) | 67.6 (73.3) | 523.5 / 11.3 = **46×** | 62.9 (89.6) |
| video_test_0000601 | 12000 | 48.0 (48.1) | 551.1 (775.3) | 59.1 (59.3) | 58.8 (59.6) | 507.6 / 11.0 = **46×** | 57.2 (81.4) |

## Findings

- **The fusion step is 19× to 205× faster** on 1,000 to 10,000 synthetic boxes (3D) and 30× to 191× (1D); the C++ clustering alone is 61× to 537× (3D) and 65× to 292× (1D) faster than the reference's Python loop. The native call is 7% to 23% faster than the drop-in, which also runs the reference's prefilter.
- **3D end to end: no measurable gain.** The detector takes 8 to 35 s for four passes, and the fusion is 5 to 21 ms with the bundle's setting. The four variants differ by less than the run-to-run spread (the p95 of the inference-only time is up to 6% above its median). With the dense setting (1,200 boxes) the reference's fusion alone takes 370 to 433 ms, and the end-to-end time with it is 1.5% to 6.1% above the inference-only time (35.05 s against 34.51 s, 9.82 s against 9.32 s, 10.55 s against 9.94 s, noise included); with FastPiPo the fusion takes 5 ms. That is the most a 3D TTA fusion can give on this model: a few percent, only with an artificially dense setting.
- **1D end to end: 8.0× to 9.3× faster than the ensemble-boxes route**, because ActionFormer's inference is 48 to 62 ms on precomputed features and the reference fusion of 12,000 candidates costs 480 to 525 ms. FastPiPo's fusion adds 10.6 to 12.2 ms to the inference. This is the case the library is built for (a fast model, many boxes); the features are precomputed, so a real pipeline that extracts I3D features would be dominated by that step.
- The fusion of the candidates (a weighted average of every cluster) is a different result from ActionFormer's soft-NMS; their column is there for scale only.

## Agreement

Every timed result equals the reference bit for bit (rows compared as a set where output scores tie), with the exception below, which comes from the documented difference in tie order (`docs/semantics.md`, "Documented differences from the references (v0.6)"):

- Synthetic lists (levels 1 and 2) have distinct scores by construction; all 18 results agree exactly.
- 1D: all six videos agree on the real scores.
- 3D: model scores tie (the detector runs under fp16 autocast, so scores are quantized; 2 to 844 of the 112 to 1,200 input scores per scan are equal to another one). Where the check on the real scores failed, it ran again on a copy with the ties broken by `1e-10 × index` (far below the fp16 spacing), and that agreed exactly. This applied to 3 of the 6 cases (`agreement` in the JSON records `exact_on_real_scores: false`). Reason: the reference orders equal scores with an unstable sort, FastPiPo with its tie rule, and the visit order can change which boxes join a cluster (seen during development: one scan fused to 63 clusters in ensemble-boxes and 64 in FastPiPo). The timed calls use the real scores.

## Limits

- Single machine, shared GPU, one model per dimension, three scans per 3D setting and three repeats: numbers are indicative, not final. With three repeats the p95 of level 3a is close to the maximum.
- The 3D detector's own box limit (`detections_per_img` 300) and its NMS keep the fusion input small; with the bundle's setting 3D fusion is under 0.1% of the end-to-end time. A different 3D detector with many raw candidates would change that.
- Level 3b times the model on precomputed features (inference of 48 to 62 ms for a video of up to several minutes), not feature extraction.
- The speedups are against the numba-compiled 3D reference and the vectorized 1D reference of ensemble-boxes 1.0.11 as installed from PyPI; there is no faster open-source baseline for these two functions that we know of.

## Data, models and licenses

Nothing below is in the repository; it lives under `~/datasets/` and is downloaded by the steps under "Reproduce".

- **MONAI `lung_nodule_ct_detection` bundle 0.6.9** (Hugging Face mirror of the MONAI model zoo, `model.pt` md5 `b2e732a7c2786e2f8398fa45293b1e73`): Apache License 2.0, Copyright MONAI Consortium. Trained on LUNA16 fold 0 (the validation scans were not training data).
- **LUNA16** (`subset0.zip` md5 `1065b0f42b8c25cf29260fd924a3c3a2`, 6.5 GB, from Zenodo record 3723295, and the MONAI data-split files, md5 `4e0727af677b399b41d539700ae62916`): CC BY 4.0, derived from LIDC-IDRI (CC BY 3.0, The Cancer Imaging Archive). Credit: Setio et al., "Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in computed tomography images: the LUNA16 challenge", Medical Image Analysis 2017; Armato et al., Medical Physics 38 (2011); Clark et al., Journal of Digital Imaging 26 (2013). We use 67 fold-0 validation scans.
- **ActionFormer** (`happyharrycn/actionformer_release` at commit `61ea7eb9308a568b0cf45e3804830836e30061de`): MIT License, Copyright (c) 2021 University of Wisconsin-Madison. Cloned outside the repository and imported from there; none of its code is copied into FastPiPo. Its C++ NMS extension was built with the installed PyTorch. It ran under NumPy 2.5.4 and PyTorch 2.11 although its `INSTALL.md` asks for NumPy 1.23 or older; only `libs/utils/metrics.py`, which is not used here, needs the old NumPy.
- **THUMOS14 I3D features and annotations** (`thumos.tar.gz`, md5 `375f76ffbf7447af1035e694971ec9b2`, from the ActionFormer authors) and the authors' THUMOS14 checkpoint (`epoch_034.pth.tar`): the THUMOS14 page gives no license and asks to cite Jiang et al., "THUMOS Challenge: Action Recognition with a Large Number of Classes" (2014). We use the 212 test videos' features for inference only; nothing is redistributed.

## Reproduce

```bash
pip install -r requirements-bench.txt                  # plus ensemble-boxes, numba, torch as pinned there
# levels 1 and 2
python benchmarks/python/bench_v0_6.py --skip-e2e --out /tmp/synthetic.json
# level 3b: clone ActionFormer, build libs/utils (python setup.py build_ext --inplace), unpack thumos.tar.gz under
# data/ and the checkpoint under pretrained/ (INSTALL.md and README of the clone), then
python benchmarks/python/bench_v0_6.py --only 1d --skip-synthetic --top 6 --actionformer <clone> \
    --thumos-ckpt <epoch_034.pth.tar> --out /tmp/e2e1d.json
# level 3a: python -m monai.bundle download lung_nodule_ct_detection --bundle_dir <dir>; unpack LUNA16 subset0 and the
# data split; extract the 67 validation scans listed in mhd_original/dataset_fold0.json into --luna-dir
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python benchmarks/python/bench_v0_6.py --only 3d --skip-synthetic \
    --top 3 --e2e-repeats 3 --out /tmp/e2e3d.json
python benchmarks/python/summarize_v0_6.py <merged>.json   # tables
```

`v0_6.json` is the concatenation of the `results` of the three runs, with their environments under `parts`.
