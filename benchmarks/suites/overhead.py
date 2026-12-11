"""The fixed cost of one call: every public function that takes boxes, maps or images, at N = 10 (v0.20).

At ten boxes the algorithm costs almost nothing, so what is timed is validation, dtype handling, dispatch and the
result objects: the cost every small-N row of the other benchmarks pays. There is no reference here (each function's
reference is timed in the benchmark of its feature); the inputs are float32 C-contiguous, the zero-copy path.
"""

from __future__ import annotations

import numpy as np

from benchmarks.harness.registry import Case, Context, benchmark

N = 10


def _boxes(n, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 600, (n, 2))
    wh = rng.uniform(20, 80, (n, 2))
    boxes = np.concatenate([xy, xy + wh], axis=1).astype(np.float32)
    scores = rng.permutation(np.linspace(0.3, 0.95, n)).astype(np.float32)
    return boxes, scores, rng.integers(0, 3, n).astype(np.int64)


def _calls():
    import fastpipo as fpp

    b, s, c = _boxes(N)
    sahi_arr = np.concatenate([b, s[:, None], c[:, None].astype(np.float32)], axis=1)
    tiles = fpp.tile_grid((1080, 1920), 512, overlap_ratio=0.2)
    image = np.zeros((1080, 1920, 3), np.uint8)
    counts = np.array([N] + [0] * (len(tiles) - 1))
    unit = b / 700.0
    logits = np.random.default_rng(1).normal(size=(N, 80)).astype(np.float32)
    yolo = np.random.default_rng(2).uniform(0, 1, (1, 84, 100)).astype(np.float32)
    yolo[:, :4] *= 600
    e2e = np.concatenate([b, s[:, None], c[:, None].astype(np.float32)], axis=1)[None]
    kpt = np.random.default_rng(3).uniform(0, 600, (N, 17, 3)).astype(np.float32)
    kpt[..., 2] = 1.0
    meta = fpp.TopDownMeta.from_boxes(b, input_size=(256, 192), rule="rtmlib")
    rng = np.random.default_rng(4)
    sx, sy = rng.random((N, 17, 384), np.float32), rng.random((N, 17, 512), np.float32)
    heatmaps = rng.random((N, 17, 64, 48), np.float32)
    tmeta = fpp.TopDownMeta.from_boxes(b, input_size=(256, 192), rule="transformers")
    masks = np.zeros((N, 64, 64), bool)
    for i in range(N):
        masks[i, i : i + 20, i : i + 20] = True
    calls = {
        "nms": lambda: fpp.nms(b, s, c),
        "greedy_nmm": lambda: fpp.greedy_nmm(b, s, c),
        "nmm": lambda: fpp.nmm(b, s, c),
        "soft_nms": lambda: fpp.soft_nms(b, s, c),
        "weighted_boxes_fusion": lambda: fpp.weighted_boxes_fusion(unit, s, c),
        "non_maximum_weighted": lambda: fpp.non_maximum_weighted(unit, s, c),
        "box_iou": lambda: fpp.box_iou(b, b),
        "mask_iou": lambda: fpp.mask_iou(masks, masks),
        "merge_tiles": lambda: fpp.merge_tiles(b, s, c, tile_counts=counts, tiles=tiles),
        "tile_grid": lambda: fpp.tile_grid((1080, 1920), 512, overlap_ratio=0.2),
        "crop_tiles": lambda: fpp.crop_tiles(image, tiles),
        "classify": lambda: fpp.classify(logits, activation="softmax"),
        "decode_yolo": lambda: fpp.decode_yolo(yolo),
        "decode_end2end": lambda: fpp.decode_end2end(e2e),
        "oks_nms": lambda: fpp.oks_nms(kpt, s),
        "soft_oks_nms": lambda: fpp.soft_oks_nms(kpt, s),
        "decode_simcc": lambda: fpp.decode_simcc(sx, sy, meta),
        "decode_vitpose": lambda: fpp.decode_vitpose(heatmaps, tmeta),
        "sahi_nms": lambda: fpp.sahi.nms(sahi_arr, class_agnostic=True),
        "sahi_greedy_nmm": lambda: fpp.sahi.greedy_nmm(sahi_arr),
    }
    return calls


@benchmark(
    name="overhead.call.synthetic", level="postprocess", params={"warmup": 50, "repeats": 500},
    smoke_params={"warmup": 2, "repeats": 5},
    notes=("The fixed cost of one call at N = 10 (validation, dtype handling, dispatch, result objects) for every public "
           "function that takes boxes, maps or images, on float32 C-contiguous input. No reference: the references are "
           "timed in the benchmark of each feature. decode_vitpose uses the transformers rule (no cv2)."),
)
def call(ctx: Context):
    for name, fn in _calls().items():
        yield Case(f"{name} N={N}", {"n": N, "function": name}, {f"fpp_{name}": fn}, check=lambda: "unchecked")
