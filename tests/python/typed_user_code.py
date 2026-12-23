"""Calls that the documentation shows or allows. mypy must accept them (`python -m mypy`), and they must run
(`test_typing.py`)."""

import numpy as np

import fastpipo as fpp

boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10]], np.float32)
scores = np.array([0.9, 0.8], np.float32)
thr = np.float32(0.5)
fpp.greedy_nmm(boxes, scores, threshold=thr)
fpp.nmm(boxes, scores, threshold=thr)
fpp.nms(boxes, scores, threshold=thr)
fpp.soft_nms(boxes, scores, sigma=thr, score_threshold=thr)
fpp.weighted_boxes_fusion(boxes, scores, threshold=thr)
fpp.non_maximum_weighted(boxes, scores, threshold=thr)
fpp.merge_tiles(boxes, scores, tile_counts=[1, 1], tiles=np.array([[0, 0], [5, 0]]), threshold=thr)
fpp.classify(scores, activation="none").above(thr)

inter_area = 3  # cv2.INTER_AREA
modes = [
    fpp.Resize(8, interpolation=inter_area),
    fpp.Letterbox(8, interpolation=inter_area, pad_value=(114, 114, 114)),
    fpp.ResizeShorter(8, interpolation=inter_area, pad_value=[0, 0, 0]),
    fpp.ResizeCrop(8, 8, interpolation=inter_area),
    fpp.NoResize(pad_value=(0.5,)),
    fpp.NoResize(pad_value=thr),
]
fpp.Normalize(thr, mean=(0.5, 0.5, 0.5), std=thr)
fpp.Quantize(thr, 3)
fpp.tile_grid((100, 200), 64, overlap_ratio=(thr, 0.2), order="hw")

meta = fpp.ImageMeta((10, 10), (10, 10), (1.0, 1.0), (0, 0), (0, 0, 0, 0), (0, 0), (10, 10))
batch = fpp.BatchMeta([meta, meta])
batch.to_original(boxes, image_index=np.array([0, 1]))
batch.to_input(boxes, image_index=[0, 1])
fpp.paste_masks(np.ones((2, 4, 4), np.float32), boxes, fpp.BatchMeta([meta]), threshold=thr)
fpp.resize_masks(np.ones((2, 4, 4), np.float32), meta, threshold=thr)
fpp.decode_rtmo(np.zeros((2, 1, 5)), np.zeros((2, 1, 17, 3)), ratio=np.array([0.5, 1.0]), score_threshold=thr)
