"""Top-down pose and RTMO against the reference code (ported from ``bench_top_down.py``).

References: rtmlib 0.0.16 (loaded from its wheel, never installed), transformers' ``VitPoseImageProcessor`` and scipy.
Equality with the reference is the gate of these functions (``tests/python/golden/``); speed is a by-product. The rows the
documentation states: ``decode_simcc`` against rtmlib's per-box loop (one read of each SimCC row since v0.20); the input
path (crop and normalize) against rtmlib's per-box preprocess and the transformers processor; ViTPose decoding with the
transformers rule; the RTMO NMS and decode; the Gaussian kernel against scipy's. Level 3 (a real pose model end to end) needs ONNX or
checkpoint files and is not part of this suite.
"""

from __future__ import annotations

import numpy as np

from benchmarks.harness import rtmlib_reference
from benchmarks.harness.registry import Case, Context, benchmark

IN_HW = (256, 192)
_PARAMS = {"warmup": 2, "repeats": 10, "slow_repeats": 5}
_SMOKE = {"small": True}
NEEDS = ("cpu", "rtmlib-wheel")


def boxes_for(n, seed=0):
    rng = np.random.default_rng(seed)
    x1, y1 = rng.uniform(0, 400, n), rng.uniform(0, 250, n)
    w, h = rng.uniform(40, 200, n), rng.uniform(80, 220, n)
    return np.stack([x1, y1, x1 + w, y1 + h], axis=1).astype(np.float32)


def synthetic_heatmaps(n, k, h=64, w=48, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(0, w - 1, (n, k, 1, 1)), rng.uniform(0, h - 1, (n, k, 1, 1))
    maps = np.exp(-0.5 * (((xx - cx) / 2.5) ** 2 + ((yy - cy) / 2.5) ** 2))
    return (maps + rng.normal(0, 0.004, maps.shape)).astype(np.float32)


def synthetic_simcc(n, k, seed=0):
    rng = np.random.default_rng(seed)

    def axis(width):
        grid = np.arange(width)[None, None, :]
        c = rng.uniform(0, width, (n, k, 1))
        return (np.exp(-0.5 * ((grid - c) / 6.0) ** 2) + rng.normal(0, 0.01, (n, k, width))).astype(np.float32)

    return axis(IN_HW[1] * 2), axis(IN_HW[0] * 2)


def _rt():
    try:
        return rtmlib_reference.load()
    except rtmlib_reference.ReferenceUnavailable as exc:  # the needs check cannot see an unusable cached wheel
        raise AssertionError(f"rtmlib reference unavailable: {exc}") from exc


def _unchecked():
    return "unchecked"


@benchmark(
    name="top_down.kernel.synthetic", level="kernel", needs=NEEDS, params=_PARAMS, smoke_params=_SMOKE,
    notes=("The C++ kernels against what they replace: row_argmax against np.argmax + np.amax on SimCC rows, "
           "gaussian_reflect against scipy.ndimage.gaussian_filter per map, rtmlib_nms against rtmlib's nms."),
)
def kernel(ctx: Context):
    from fastpipo import _core

    p = ctx.params
    small = p.get("small", False)
    rng = np.random.default_rng(0)
    for rows in ((17 * 2,) if small else (17 * 8, 133 * 32)):
        x = rng.random((rows, 384)).astype(np.float32)
        yield Case(f"row_argmax {rows} rows x 384", {"rows": rows},
                   {"fastpipo_core_row_argmax": lambda x=x: _core.row_argmax_f32(x),
                    "numpy_argmax_amax": lambda x=x: (np.argmax(x, axis=1), np.amax(x, axis=1))}, check=_unchecked)
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:
        gaussian_filter = None
    if gaussian_filter is not None:
        from fastpipo._top_down import _gaussian_weights

        weights = _gaussian_weights(5)
        for count in ((17,) if small else (17 * 8, 133 * 8)):
            maps = synthetic_heatmaps(1, count)[0]
            yield Case(f"gaussian_reflect {count} maps 64x48, radius 5", {"maps": count},
                       {"fastpipo_core_gaussian_reflect": lambda maps=maps: _core.gaussian_reflect_f32(maps, weights),
                        "scipy_gaussian_filter": lambda maps=maps: [
                            gaussian_filter(m, sigma=0.8, radius=(5, 5), axes=(0, 1)) for m in maps]},
                       check=_unchecked)
    rt = _rt()
    for n in ((200,) if small else (2000, 8400)):
        b = rng.uniform(0, 600, (n, 2))
        boxes = np.concatenate([b, b + rng.uniform(20, 80, (n, 2))], axis=1).astype(np.float32)
        scores = rng.random(n).astype(np.float32)
        order = np.ascontiguousarray(np.argsort(scores, kind="stable")[::-1], dtype=np.int64)
        thr = float(np.float32(0.45))
        yield Case(f"rtmlib_nms N={n}", {"n": n},
                   {"fastpipo_core_rtmlib_nms": lambda boxes=boxes, order=order, thr=thr: _core.rtmlib_nms_f32(boxes, order, thr),
                    "rtmlib_nms": lambda boxes=boxes, scores=scores: rt.od_post_processings.nms(boxes, scores, 0.45)},
                   check=_unchecked, repeats=p["repeats"] if n < 5000 else p["slow_repeats"])


@benchmark(
    name="top_down.full.synthetic", level="postprocess", needs=NEEDS, params=_PARAMS, smoke_params=_SMOKE,
    notes=("fpp.top_down_crop + Preprocessor against rtmlib's per-box preprocess and transformers' VitPoseImageProcessor; "
           "decode_simcc against rtmlib's per-box RTMPose.postprocess; decode_vitpose (both rules) against "
           "ViTPose.postprocess and keypoints_from_heatmaps per box; decode_rtmo against RTMO.postprocess. The rtmlib rule "
           "of decode_vitpose calls cv2.GaussianBlur once per map, as rtmlib does, and that blur is most of its time; at "
           "one box the fixed cost of a call is the rest, so the one-box rows gain least."),
)
def full(ctx: Context):
    import fastpipo as fpp

    p = ctx.params
    small = p.get("small", False)
    rt = _rt()
    rng0 = np.random.default_rng(1)
    img = rng0.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    mean, std = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)
    pose_tool = rtmlib_reference.tool(rt.rtmpose.RTMPose, (IN_HW[1], IN_HW[0]), mean, std)
    pre = fpp.Preprocessor(resize=None, normalize=fpp.Normalize(1.0, mean, std, arithmetic="float64"),
                           input_order="bgr", output_order="bgr", layout="nhwc")
    try:
        from transformers import VitPoseImageProcessor

        tv_proc = VitPoseImageProcessor()
    except ImportError:
        tv_proc = None
    counts = (1, 4) if small else (1, 8, 32, 128)
    for n in counts:
        boxes = boxes_for(n)

        def fast_input(boxes=boxes):
            crops, _ = fpp.top_down_crop(img, boxes, input_size=IN_HW, rule="rtmlib")
            return pre(list(crops))

        yield Case(f"rtmlib input N={n}, 256x192", {"n": n}, {
            "fastpipo_crop_normalize": fast_input,
            "rtmlib_preprocess_loop": lambda boxes=boxes: [pose_tool.preprocess(img, b) for b in boxes]}, check=_unchecked)
        if tv_proc is not None:
            rgb = img[..., ::-1].copy()
            xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
            tv_pre = fpp.Preprocessor(resize=None, normalize=fpp.Normalize.transformers(tv_proc.image_mean, tv_proc.image_std),
                                      input_order="rgb", output_order="rgb")

            def fast_tv(xywh=xywh, rgb=rgb, tv_pre=tv_pre):
                crops, _ = fpp.top_down_crop(rgb, xywh, input_size=IN_HW, rule="transformers", box_format="xywh")
                return tv_pre(list(crops))

            yield Case(f"transformers input N={n}, 256x192", {"n": n}, {
                "fastpipo_crop_normalize": fast_tv,
                "transformers_processor": lambda xywh=xywh, rgb=rgb: tv_proc(images=rgb, boxes=[xywh], return_tensors="pt")},
                check=_unchecked)
    for n in counts:
        meta = fpp.TopDownMeta.from_boxes(boxes_for(n), input_size=IN_HW, rule="rtmlib")
        sx, sy = synthetic_simcc(n, 133)
        yield Case(f"decode_simcc N={n}, K=133", {"n": n}, {
            "fastpipo_decode_simcc": lambda sx=sx, sy=sy, meta=meta: fpp.decode_simcc(sx, sy, meta),
            "rtmlib_postprocess_loop": lambda sx=sx, sy=sy, meta=meta, n=n: [
                pose_tool.postprocess((sx[i : i + 1], sy[i : i + 1]), meta.centers[i], meta.scales[i]) for i in range(n)]},
            check=_unchecked)
        depth_tool = rtmlib_reference.tool(rt.rtmpose3d.RTMPose3d, (IN_HW[1], IN_HW[0]), z_range=2.1744869)
        yield Case(f"decode_simcc_3d N={n}, K=133", {"n": n}, {
            "fastpipo_decode_simcc_3d": lambda sx=sx, sy=sy, meta=meta: fpp.decode_simcc_3d(sx, sy, sy, meta),
            "rtmlib_postprocess_loop": lambda sx=sx, sy=sy, meta=meta, n=n: [
                depth_tool.postprocess((sx[i : i + 1], sy[i : i + 1], sy[i : i + 1]), meta.centers[i], meta.scales[i])
                for i in range(n)]},
            check=_unchecked)
    vit_tool = rtmlib_reference.tool(rt.vitpose.ViTPose, (IN_HW[1], IN_HW[0]))
    for n in ((1, 4) if small else (1, 8, 32)):
        maps = synthetic_heatmaps(n, 17)
        meta = fpp.TopDownMeta.from_boxes(boxes_for(n), input_size=IN_HW, rule="rtmlib")
        yield Case(f"decode_vitpose rtmlib rule N={n}, K=17, 64x48", {"n": n}, {
            "fastpipo_decode_vitpose": lambda maps=maps, meta=meta: fpp.decode_vitpose(maps, meta),
            "rtmlib_postprocess_loop": lambda maps=maps, meta=meta, n=n: [
                vit_tool.postprocess([maps[i : i + 1].copy()], meta.centers[i], meta.scales[i]) for i in range(n)]},
            check=_unchecked)
        if tv_proc is not None:
            tmeta = fpp.TopDownMeta.from_boxes(boxes_for(n), input_size=IN_HW, rule="transformers")
            yield Case(f"decode_vitpose transformers rule N={n}, K=17, 64x48", {"n": n}, {
                "fastpipo_decode_vitpose": lambda maps=maps, tmeta=tmeta: fpp.decode_vitpose(maps, tmeta),
                "transformers_keypoints_from_heatmaps_loop": lambda maps=maps, tmeta=tmeta, n=n: [
                    tv_proc.keypoints_from_heatmaps(maps[i : i + 1], tmeta.centers[i : i + 1], tmeta.scales[i : i + 1])
                    for i in range(n)]}, check=_unchecked)
    rtmo_tool = rtmlib_reference.tool(rt.rtmo.RTMO, (640, 640), None, None)
    rng = np.random.default_rng(3)
    for n in ((200,) if small else (2000, 8400)):
        centers = rng.uniform(100, 540, (max(n // 12, 3), 2))
        c = centers[rng.integers(0, len(centers), n)] + rng.normal(0, 14, (n, 2))
        wh = rng.uniform(30, 90, (n, 2))
        det = np.concatenate([c - wh / 2, c + wh / 2, rng.random((n, 1))], axis=1)[None].astype(np.float32)
        pose = np.concatenate([rng.uniform(0, 640, (n, 17, 2)), rng.random((n, 17, 1))], axis=2)[None].astype(np.float32)
        yield Case(f"decode_rtmo N={n}, K=17, score_thr 0.7", {"n": n}, {
            "fastpipo_decode_rtmo": lambda det=det, pose=pose: fpp.decode_rtmo(det, pose, ratio=0.5),
            "rtmlib_postprocess": lambda det=det, pose=pose: rtmo_tool.postprocess([det.copy(), pose.copy()], 0.5, 0.45, 0.7)},
            check=_unchecked, repeats=p["repeats"] if n < 5000 else p["slow_repeats"])
