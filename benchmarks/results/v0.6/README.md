# v0.6 benchmarks: 3D and 1D weighted box fusion

Question: how much faster are `fastpipo.ensemble_boxes.weighted_boxes_fusion_3d` and `_1d` (and the native `fpp.weighted_boxes_fusion` on `(N, 2, 3)` and `(N, 2)`) than ensemble-boxes 1.0.11, and how much of that reaches the end-to-end time of a real model?

There is no speed gate for v0.6 (decision log, 4 Dec 2026): correctness is the gate. Every timed FastPiPo result was compared with the reference before timing (see "Agreement").

Scripts: `benchmarks/python/bench_v0_6.py`, `summarize_v0_6.py`; data in `v0_6.json` (three runs merged, see "Reproduce"). Probes of the reference rules: `benchmarks/results/v0.6_step0/`.

## What was timed

Median and p95 in ms; the variants of one case are timed interleaved after one warm-up call (so the reference's numba kernel is compiled).

1. **Kernel**: the clustering of one label. Reference: its own loop (`find_matching_box` or `find_matching_line_segment_quickly` plus `get_weighted_box`) on the rows of its prefilter. FastPiPo: the C++ call `_core.eb_fuse_nd` on the same rows.
2. **Full postprocess**: the drop-in function, and the native call, against `ensemble_boxes` on synthetic 3-model lists (`ensemble_3d_lists`, `ensemble_1d_lists`, 1,000 to 10,000 boxes, three classes, coordinates in [0, 1], `iou_thr` 0.55).
3. **End to end**, with public models: inference (including its pre- and post-processing around the model) plus the fusion, every variant running the model again.
   - **3D**: MONAI `lung_nodule_ct_detection` (3D RetinaNet) on LUNA16 fold-0 validation scans (resampled to 0.703 × 0.703 × 1.25 mm as the bundle does, AMP as the bundle does). Test-time augmentation: the original volume and flips along x, y and z (four passes); boxes are mapped back to the unflipped frame and normalized by the volume size; fusion with `iou_thr` 0.3. Two detector settings: the bundle's (`score_thresh` 0.02), and a labeled dense one (`score_thresh` 0.001, every pass keeps the 300 boxes of `detections_per_img`, so 1,200 boxes per scan). Scans are ranked by their raw box count over all 67 validation scans; the three densest per setting are timed (3 samples each, because one TTA set takes 8 to 35 s).
   - **1D**: ActionFormer (official release, THUMOS14, I3D features, the authors' checkpoint) on the 212 test videos. Its model output is set to the **candidates before its NMS step** (`nms_method: none`, `pre_nms_topk` 2000 per pyramid level as in `thumos_i3d.yaml`); these are fused with `weighted_boxes_fusion_1d` (one model, `iou_thr` 0.5, `skip_box_thr` 0.001) instead of ActionFormer's soft-NMS. Segments are normalized by the video duration. The six videos with the most candidates are timed (all six sit at the cap of 12,000 candidates); 7 samples.
   - "ActionFormer soft-NMS alone" is the model's own post-processing on the same candidates, timed for scale. It is a different algorithm and not a baseline.
   - The native column clamps the input to [0, 1] and drops zero-size boxes inside the timed call, because the native API uses its input as given and the drop-in's prefilter does both.

## Results

Machine: Intel Xeon Gold 5218 (64 logical CPUs), Quadro RTX 8000 (shared with other users; their processes were on both GPUs during the runs, and the CPU load average was 1 to 5), Linux 5.4, Python 3.12.16, NumPy 2.5.4, numba 0.68.1 (64 threads, not used by the reference's 3D kernel), PyTorch 2.11.0+cu126 (32 threads), MONAI 1.6.2, ITK 5.4.8, ensemble-boxes 1.0.11, FastPiPo 0.6.0. The JSON records the commit of each run (`41afc61`, clean working tree).

### Levels 1 and 2 (synthetic, ensemble-boxes / FastPiPo, median (p95))

| Function | Boxes | Kernel | Drop-in | Native |
| --- | ---: | ---: | ---: | ---: |
| 3D | 999 | 20.9 (26.6) / 0.30 (0.35) = **69×** | 59.3 (63.4) / 2.90 (2.98) = **20×** | 59.3 / 2.34 (2.43) = **25×** |
| 3D | 3,000 | 157.6 (163.7) / 0.73 (0.79) = **216×** | 460.4 (473.2) / 6.06 (6.39) = **76×** | 460.4 / 6.14 (6.28) = **75×** |
| 3D | 9,999 | 1700.1 (1773.2) / 3.09 (3.27) = **550×** | 4920.5 (4999.1) / 20.0 (20.2) = **246×** | 4920.5 / 23.2 (23.7) = **212×** |
| 1D | 999 | 18.1 (19.1) / 0.26 (0.29) = **69×** | 48.0 (54.0) / 1.55 (1.71) = **31×** | 48.0 / 1.17 (1.41) = **41×** |
| 1D | 3,000 | 67.8 (87.2) / 0.60 (0.74) = **113×** | 206.9 (208.7) / 2.84 (2.94) = **73×** | 206.9 / 2.44 (2.79) = **85×** |
| 1D | 9,999 | 500.2 (505.7) / 1.71 (1.79) = **293×** | 1400.3 (1436.1) / 7.24 (7.30) = **193×** | 1400.3 / 7.59 (7.75) = **185×** |

The reference's time grows with the square of the box count (a Python loop that scans every cluster for every box); FastPiPo's grows about linearly, so the ratio grows with the size. The drop-in includes the reference's prefilter and its `argsort` calls; the native call includes its validation and FastPiPo's own tie-rule sort, so the two are within about 20% of each other and neither is always faster. The 9,999-box rows have 5 samples (the p95 is close to the maximum).

### Level 3a: 3D, MONAI lung nodule detection on LUNA16 fold 0, flip TTA (ms, median (p95); 3 samples each, so the p95 is close to the maximum)

Bundle setting (`score_thresh` 0.02, 112 to 292 boxes fused):

| Scan | Boxes fused | inference only | + ensemble-boxes | + FastPiPo drop-in | + native | fusion alone, ref / drop-in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| …28903732 | 292 | 33595.3 (34375.3) | 33935.2 (34061.4) | 33807.3 (34095.1) | 33817.5 (34032.7) | 21.1 / 2.05 = **10×** |
| …73289517 | 138 | 8224.9 (8397.7) | 8267.2 (8294.8) | 8295.8 (8326.3) | 8205.1 (8283.8) | 6.82 / 1.69 = **4.0×** |
| …48200410 | 112 | 8928.3 (9111.1) | 9029.7 (9117.8) | 9054.1 (9287.8) | 9098.9 (9181.0) | 4.63 / 1.56 = **3.0×** |

Dense setting (`score_thresh` 0.001, 1,200 boxes fused):

| Scan | Boxes fused | inference only | + ensemble-boxes | + FastPiPo drop-in | + native | fusion alone, ref / drop-in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| …28903732 | 1200 | 34723.1 (35031.5) | 35072.9 (35868.4) | 34530.4 (34883.7) | 34603.3 (34727.4) | 358.2 / 4.58 = **78×** |
| …73289517 | 1200 | 9333.0 (9473.8) | 9839.6 (9848.8) | 9393.1 (9447.8) | 9453.7 (9469.1) | 427.9 / 4.45 = **96×** |
| …48200410 | 1200 | 10383.7 (10714.0) | 10851.1 (10909.1) | 10471.3 (10501.2) | 10486.6 (10501.6) | 442.4 / 5.04 = **88×** |

### Level 3b: 1D, ActionFormer on THUMOS14, candidates before its NMS (ms, median (p95), 7 samples)

| Video | Candidates | inference only | + ensemble-boxes | + FastPiPo drop-in | + native | fusion alone, ref / drop-in | ActionFormer soft-NMS alone (different algorithm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| video_test_0000007 | 12000 | 48.4 (48.8) | 538.4 (545.8) | 57.9 (58.6) | 58.6 (59.2) | 491.5 / 9.47 = **52×** | 98.8 (110.4) |
| video_test_0000188 | 12000 | 50.4 (51.1) | 550.3 (556.4) | 61.7 (68.9) | 62.0 (65.2) | 492.7 / 10.6 = **46×** | 97.2 (104.2) |
| video_test_0000355 | 12000 | 53.3 (59.7) | 518.0 (529.9) | 63.4 (69.2) | 64.5 (69.3) | 464.9 / 10.6 = **44×** | 101.2 (121.2) |
| video_test_0000379 | 12000 | 63.2 (68.9) | 572.6 (587.2) | 72.9 (74.1) | 73.7 (74.7) | 508.9 / 10.1 = **51×** | 93.5 (124.7) |
| video_test_0000464 | 12000 | 57.1 (62.7) | 576.1 (606.4) | 67.8 (73.9) | 67.6 (74.0) | 509.7 / 9.84 = **52×** | 90.5 (118.2) |
| video_test_0000601 | 12000 | 48.3 (48.5) | 546.1 (550.2) | 58.2 (60.2) | 58.7 (59.3) | 493.9 / 9.92 = **50×** | 61.0 (78.3) |

## Findings

- **The fusion step is 20× to 246× faster** on 1,000 to 10,000 synthetic boxes (3D) and 31× to 193× (1D); the C++ clustering alone is 69× to 550× (3D) and 69× to 293× (1D) faster than the reference's Python loop.
- **3D end to end: no measurable gain.** The detector takes 8 to 35 s for four passes, and the fusion is 5 to 21 ms with the bundle's setting. The four variants differ by less than the run-to-run spread (the p95 of the inference-only time is up to 3% above its median). With the dense setting (1,200 boxes) the reference's fusion alone takes 358 to 442 ms, and the end-to-end time with it is 1.0% to 5.4% above the inference-only time (35.07 s against 34.72 s, 9.84 s against 9.33 s, 10.85 s against 10.38 s, noise included); with FastPiPo the fusion takes 4.5 to 5 ms. That is the most a 3D TTA fusion can give on this model: a few percent, only with an artificially dense setting.
- **1D end to end: 7.9× to 9.4× faster than the ensemble-boxes route**, because ActionFormer's inference is 48 to 63 ms on precomputed features and the reference fusion of 12,000 candidates costs 465 to 510 ms. FastPiPo's fusion adds 9.5 to 11.3 ms to the inference. This is the case the library is built for (a fast model, many boxes); the features are precomputed, so a real pipeline that extracts I3D features would be dominated by that step.
- The fusion of the candidates (a weighted average of every cluster) is a different result from ActionFormer's soft-NMS; their column is there for scale only.

## Agreement

Every timed result equals the reference bit for bit (rows compared as a set where output scores tie), and the drop-in does so on the real scores in all 12 level-3 cases, although model scores tie: 6 to 24 of the 12,000 candidate scores of a video, and 2 to 844 of the 112 to 1,200 input scores of a 3D scan (fp16 autocast quantizes them). Since the final review the drop-in orders equal scores with the reference's own `argsort` calls (`docs/semantics.md`), so ties no longer change its result.

- Synthetic lists (levels 1 and 2) have distinct scores by construction; all 18 results agree exactly.
- The **native** call uses FastPiPo's tie rule, which can fuse tied boxes in another order and change the last float32 bit of a box (seen during development: one scan fused to 63 clusters in ensemble-boxes and 64 with the tie rule). For 3 of the 6 3D scans the native result agrees exactly only on a copy of the scores with the ties broken by `1e-10 × index` (far below the fp16 spacing); `agreement` in the JSON records `exact_on_real_scores: false` for them. The timed calls use the real scores.

## Limits

- Single machine, shared GPU, one model per dimension, three scans per 3D setting and three repeats: numbers are indicative, not final. With fewer than 10 samples the p95 is close to the maximum (the tables above say how many samples a row has).
- The 3D detector's own box limit (`detections_per_img` 300) and its NMS keep the fusion input small; with the bundle's setting 3D fusion is under 0.1% of the end-to-end time. A different 3D detector with many raw candidates would change that.
- Level 3b times the model on precomputed features (inference of 48 to 63 ms for a video of up to several minutes), not feature extraction.
- The speedups are against the numba-compiled 3D reference and the vectorized 1D reference of ensemble-boxes 1.0.11 as installed from PyPI; there is no faster open-source baseline for these two functions that we know of.
- The reference's order of tied scores comes from NumPy's `argsort`, which depends on the NumPy build and the CPU; the drop-in matches it on the machine it runs on.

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
