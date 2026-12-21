# Oriented boxes

`(N, 4, 2)` corner arrays are supported by `nms`, `greedy_nmm`, `soft_nms` and `merge_tiles` with supervision
semantics, which is the default for that shape. The results match supervision's (0.32.3 and 0.33) oriented-box
filters bit for bit (corners, envelopes, scores, classes) whenever the scores within a class are
distinct. With tied scores supervision orders them with an unstable sort, so its output can differ.

```python
import numpy as np
import fastpipo as fpp

corners = np.array([[[0, 0], [40, 0], [40, 10], [0, 10]],
                    [[1, 0], [41, 0], [41, 10], [1, 10]]], dtype=np.float32)   # (N, 4, 2)
scores = np.array([0.9, 0.8], dtype=np.float32)
r = fpp.greedy_nmm(corners, scores, class_ids=None, threshold=0.5, metric="iou")
r.boxes   # (K, 4, 2) merged corners
r.xyxy    # (K, 4) envelopes of the merged corners
fpp.nms(corners, scores, threshold=0.5).keep    # indices of kept boxes
```

`fpp.soft_nms(corners, scores, class_ids, sigma=0.5)` reproduces supervision's oriented soft-NMS and returns
float64 scores; `semantics="ensemble_boxes"` raises `ValueError` there (ensemble-boxes has no oriented
soft-NMS), and `fpp.weighted_boxes_fusion` on corners raises `NotImplementedError` (neither reference defines it;
use the rotated and quadrangle functions of `fastpipo.ensemble_boxes`, see [fusion](fusion.md)).

`semantics="sahi"` with oriented boxes raises `ValueError`: SAHI has no oriented-box geometry (it
merges the axis-aligned envelopes, which the SAHI classes already reproduce). `fpp.nmm` raises too,
because supervision has no transitive NMM. Corners must form convex quadrilaterals; this is not
checked. The rules are in [semantics](../semantics.md#semanticssupervision-on-obb-verified-on-supervision-0323).

## Notebook

[oriented-boxes](../examples/oriented-boxes.ipynb): an aerial photo with yolo26n-obb, NMS, merging and soft-NMS on corners, checked against supervision.

## API reference

- [Merging, suppression and fusion](../api/merge.md)
- [supervision adapter](../api/supervision.md)
- [ensemble-boxes drop-in](../api/ensemble_boxes.md)
