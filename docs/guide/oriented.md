# Oriented boxes

Oriented boxes are `(N, 4, 2)` corner arrays. `nms`, `greedy_nmm`, `soft_nms` and `merge_tiles` take them with
supervision's rules (the default for this shape) and match supervision 0.32.3 and 0.33 bit for bit (corners,
envelopes, scores, classes) whenever the scores within a class are distinct.

```python
import numpy as np
import fastpipo as fpp

corners = np.array([[[0, 0], [40, 0], [40, 10], [0, 10]],
                    [[1, 0], [41, 0], [41, 10], [1, 10]]], dtype=np.float32)   # (N, 4, 2)
scores = np.array([0.9, 0.8], dtype=np.float32)

r = fpp.greedy_nmm(corners, scores, threshold=0.5, metric="iou")
r.boxes                                          # (K, 4, 2) merged corners
r.xyxy                                           # (K, 4) envelopes of the merged corners
fpp.nms(corners, scores, threshold=0.5).keep     # kept rows
fpp.soft_nms(corners, scores, sigma=0.5)         # supervision's oriented soft-NMS, float64 scores
```

## Limits

- Corners must form convex quadrilaterals; this is not checked.
- With tied scores supervision orders boxes with an unstable sort, so its output can differ.
- `fpp.nmm` and `semantics="sahi"` raise `ValueError`: supervision has no transitive NMM, and SAHI has no oriented
  geometry (it merges the axis-aligned envelopes, which the SAHI classes already reproduce).
- `fpp.weighted_boxes_fusion` on corners raises `NotImplementedError`, and `soft_nms(semantics="ensemble_boxes")`
  raises `ValueError`: no reference defines them. For rotated and quadrangle fusion use `fastpipo.ensemble_boxes`
  ([fusion](fusion.md)).

The rules are in [semantics](../semantics.md#semanticssupervision-on-obb-verified-on-supervision-0323).

## See also

- Notebook: [oriented-boxes](../examples/oriented-boxes.ipynb), an aerial photo with yolo26n-obb, checked against
  supervision.
- API: [merging](../api/merge.md), [supervision adapter](../api/supervision.md),
  [ensemble-boxes drop-in](../api/ensemble_boxes.md).
