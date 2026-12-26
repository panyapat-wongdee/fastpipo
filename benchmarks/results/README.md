# Benchmark results

All numbers on this page come from **a single machine** per run (named in each run's header) and are **not final**: one
machine, one small set of models and inputs, medians of a few to a few dozen runs. Synthetic sets are not evidence about real data. Every number carries its level: *kernel* is the algorithm core,
*postprocess* is the whole post-processing call, *end to end* includes model inference. Every FastPiPo variant is timed
at 1 thread and at a second thread count (each row says which; FastPiPo's default is 1 thread); thread counts of the
references are in each run header. Inputs and their licenses: [`DATA.md`](../DATA.md). A `†` marks a case
whose p95 is more than three times its median (a noisy measurement). The sentence under a benchmark's heading is its
current description from the registry; the table is what this run measured.

Make a run with `python benchmarks/run.py run --suite quick` (CPU, about ten minutes, no downloads) or `--suite full`
(needs a GPU and the inputs of `python benchmarks/run.py fetch --all`), then `python benchmarks/run.py page <run directory>`.

## Registered benchmarks

| benchmark | level | suites | needs |
| --- | --- | --- | --- |
| `fusion.hbb.e2e.slicer` | end to end | full | gpu, visdrone-det-val, visdrone-yolo26n, visdrone-val-ranking |
| `fusion.hbb.e2e.tta` | end to end | full | gpu, visdrone-det-val, visdrone-yolo26n, visdrone-val-ranking |
| `fusion.hbb.kernel.synthetic` | kernel | quick, full | cpu |
| `fusion.hbb.postprocess.ensemble_boxes` | postprocess | quick, full | cpu |
| `fusion.hbb.postprocess.supervision` | postprocess | quick, full | cpu |
| `fusion.nd.e2e.luna16` | end to end | full | gpu, monai-lung-nodule-bundle, luna16-fold0-val, luna16-datasplit |
| `fusion.nd.e2e.thumos14` | end to end | full | gpu, actionformer, thumos14-i3d-features, thumos14-actionformer-checkpoint |
| `fusion.nd.kernel.wbf` | kernel | quick, full | cpu |
| `fusion.nd.postprocess.wbf` | postprocess | quick, full | cpu |
| `fusion.oriented.e2e.slicer` | end to end | full | gpu, dota-captures, dota-v1, yolo26n-obb |
| `fusion.oriented.e2e.tta` | end to end | full | gpu, dota-captures, dota-v1, yolo26n-obb |
| `fusion.oriented.kernel.soft_nms` | kernel | quick, full | cpu |
| `fusion.oriented.postprocess.soft_nms` | postprocess | quick, full | cpu |
| `fusion.oriented.postprocess.wbf` | postprocess | quick, full | cpu |
| `fusion.with_fusion.synthetic` | postprocess | quick, full | cpu |
| `keypoints.seam.synthetic` | postprocess | quick, full | cpu |
| `masks.e2e.inference_slicer` | end to end | full | gpu, yolov8m-seg |
| `masks.postprocess.sahi_dropin` | postprocess | quick, full | cpu |
| `masks.window.synthetic` | kernel | quick, full | cpu |
| `merge.greedy_nmm_kernel.real` | kernel | full | gpu, visdrone-captures |
| `merge.greedy_nmm_kernel.synthetic` | kernel | quick, full | cpu |
| `merge.greedy_nmm_postprocess.real` | postprocess | full | gpu, visdrone-captures |
| `merge.greedy_nmm_postprocess.synthetic` | postprocess | quick, full | cpu |
| `merge.nms_kernel.real` | kernel | full | gpu, visdrone-captures |
| `merge.nms_kernel.synthetic` | kernel | quick, full | cpu |
| `merge.nms_postprocess.real` | postprocess | full | gpu, visdrone-captures |
| `merge.nms_postprocess.synthetic` | postprocess | quick, full | cpu |
| `merge.supervision_filters.synthetic` | postprocess | quick, full | cpu |
| `obb.e2e.dota` | end to end | full | gpu, dota-captures, dota8, dota-v1, yolo26n-obb |
| `obb.kernel.dota` | kernel | full | gpu, dota-captures |
| `obb.postprocess.dota` | postprocess | full | gpu, dota-captures |
| `overhead.call.synthetic` | postprocess | full | cpu |
| `preprocess.full.synthetic` | postprocess | quick, full | cpu |
| `preprocess.kernel.synthetic` | kernel | quick, full | cpu |
| `tiling.inference_slicer.supervision` | end to end | full | gpu, visdrone-det-val, visdrone-yolo26n, visdrone-mosaic-2x2, visdrone-mosaic-4x4 |
| `tiling.sliced_sahi.imgsz1280_bs1` | end to end | full | gpu, visdrone-det-val, visdrone-yolo26n, visdrone-mosaic-2x2, visdrone-mosaic-4x4 |
| `tiling.sliced_sahi.imgsz640_bs8` | end to end | full | gpu, visdrone-det-val, visdrone-yolo26n, visdrone-mosaic-2x2, visdrone-mosaic-4x4 |
| `tiling.tile_grid_crop.synthetic` | postprocess | quick, full | cpu |
| `top_down.full.synthetic` | postprocess | full | cpu, rtmlib-wheel |
| `top_down.kernel.synthetic` | kernel | full | cpu, rtmlib-wheel |
| `ultralytics.e2e.mosaic` | end to end | full | cpu, visdrone-det-val, visdrone-yolo26n |
| `ultralytics.kernel.synthetic` | kernel | full | cpu |
| `ultralytics.postprocess.synthetic` | postprocess | full | cpu |

No timed results are committed: run the commands above on your own machine.
