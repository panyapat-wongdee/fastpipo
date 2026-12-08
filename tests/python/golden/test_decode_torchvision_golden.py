"""decode_faster_rcnn, decode_retinanet, decode_fcos and decode_ssd against torchvision 0.26.0 `postprocess_detections`.

The reference models are built with `weights=None, weights_backbone=None` (nothing is downloaded) and their
post-processing methods are called on generated head outputs. Boxes: bit-exact where the computation is + - * / and
sqrt (the linear coder of FCOS, anchors, clipping, resize), within BOX_ULP where `exp` is involved (the BoxCoder).
Scores: within S_SIGMOID / S_SOFTMAX ulp of torch (docs/semantics.md); FCOS multiplies two sigmoids and takes a sqrt, so
it gets S_FCOS. A row whose reference score is within 1e-6 of the score threshold, or ties within S ulp at a cut, is
ambiguous (counted, not a failure).
"""

import numpy as np
import pytest

import fastpipo as fpp
from decode_compare import compare, near_function, ulp_distance

torch = pytest.importorskip("torch")
tvd = pytest.importorskip("torchvision.models.detection")
from torchvision.models.detection import _utils as det_utils  # noqa: E402
from torchvision.models.detection.anchor_utils import AnchorGenerator, DefaultBoxGenerator  # noqa: E402
from torchvision.models.detection.image_list import ImageList  # noqa: E402
from torchvision.ops import boxes as box_ops  # noqa: E402

S_SIGMOID = 4
S_SOFTMAX = 8
S_FCOS = 8
BOX_ULP = 2  # exp in the BoxCoder; the linear coder (FCOS) is exact and uses 0


@pytest.fixture(scope="module")
def models():
    kw = {"weights": None, "weights_backbone": None}
    return {
        "faster": tvd.fasterrcnn_resnet50_fpn(**kw).eval(),
        "retina": tvd.retinanet_resnet50_fpn(**kw).eval(),
        "fcos": tvd.fcos_resnet50_fpn(**kw).eval(),
        "ssd": tvd.ssd300_vgg16(**kw).eval(),
    }


def reference_anchors(generator, padded, features, count):
    maps = [torch.zeros(1, 4, h, w) for h, w in features]
    out = generator(ImageList(torch.zeros(count, 3, *padded), [padded] * count), maps)
    return out


def feature_sizes(image, strides):
    return [(-(-image[0] // s), -(-image[1] // s)) for s in strides]


def resize_reference(model, boxes, shape, original):
    out = model.transform.postprocess([{"boxes": boxes}], [shape], [original])
    return out[0]["boxes"]


def check_rows(ours, ref, index, *, score_ulp, box_ulp, thr, ref_scores_all=None, near=None):
    """Compare one image: `ref` is the reference dict, `index` its source rows."""
    near = near or (lambda i: False)
    ambiguous = compare(
        ours, ref["boxes"], ref["scores"], ref["labels"], index, score_ulp=score_ulp, box_ulp=box_ulp, near=near
    )
    print(f"{len(ours.scores)} rows, {ambiguous} ambiguous")
    return ambiguous


# ---------------------------------------------------------------------------------------------------------------
# RetinaNet


def make_retina(rng, images, padded, c=91, level_shift=-3.4):
    gen = AnchorGenerator(
        tuple((x, int(x * 2 ** (1.0 / 3)), int(x * 2 ** (2.0 / 3))) for x in (32, 64, 128, 256, 512)),
        ((0.5, 1.0, 2.0),) * 5,
    )
    features = feature_sizes(padded, (8, 16, 32, 64, 128))
    anchors = reference_anchors(gen, padded, features, len(images))
    level_sizes = [h * w * 9 for h, w in features]
    n = sum(level_sizes)
    logits = rng.normal(level_shift, 1.7, (len(images), n, c)).astype(np.float32)
    reg = rng.normal(0, 0.18, (len(images), n, 4)).astype(np.float32)
    return anchors, level_sizes, logits, reg


def retina_reference(model, anchors, level_sizes, logits, reg, images, thr, iou, max_det, topk):
    model.score_thresh, model.nms_thresh, model.detections_per_img, model.topk_candidates = thr, iou, max_det, topk
    split_l = [t for t in torch.from_numpy(logits).split(level_sizes, 1)]
    split_r = [t for t in torch.from_numpy(reg).split(level_sizes, 1)]
    per_image_anchors = [list(a.split(level_sizes, 0)) for a in anchors]
    out = model.postprocess_detections({"cls_logits": split_l, "bbox_regression": split_r}, per_image_anchors, images)
    # oracle for the source rows: the same selection with the indices carried along
    index = []
    for i, shape in enumerate(images):
        rows, boxes_all, scores_all, labels_all, offset = [], [], [], [], 0
        for lg, rg, an in zip(split_l, split_r, per_image_anchors[i]):
            s = torch.sigmoid(lg[i]).flatten()
            keep = s > thr
            s = s[keep]
            top = torch.where(keep)[0]
            k = min(topk, top.numel())
            s, idx = s.topk(k)
            top = top[idx]
            a_idx = torch.div(top, lg.shape[-1], rounding_mode="floor")
            b = model.box_coder.decode_single(rg[i][a_idx], an[a_idx])
            boxes_all.append(box_ops.clip_boxes_to_image(b, shape))
            scores_all.append(s)
            labels_all.append(top % lg.shape[-1])
            rows.append(a_idx + offset)
            offset += lg.shape[1]
        keep = box_ops.batched_nms(torch.cat(boxes_all), torch.cat(scores_all), torch.cat(labels_all), iou)[:max_det]
        index.append(torch.cat(rows)[keep].numpy())
    return out, index


@pytest.mark.parametrize("opts", [{}, {"score_threshold": 0.3}, {"iou_threshold": 0.3, "max_det": 40}, {"topk_candidates": 50}], ids=str)
@pytest.mark.parametrize("sizes", [[(480, 640)], [(480, 640), (400, 600)]])
def test_decode_retinanet_matches_torchvision(models, sizes, opts):
    rng = np.random.default_rng(1)
    padded = (480, 640)
    anchors, level_sizes, logits, reg = make_retina(rng, sizes, padded)
    thr, iou = opts.get("score_threshold", 0.05), opts.get("iou_threshold", 0.5)
    max_det, topk = opts.get("max_det", 300), opts.get("topk_candidates", 1000)
    ref, index = retina_reference(models["retina"], anchors, level_sizes, logits, reg, sizes, thr, iou, max_det, topk)
    ours = fpp.decode_retinanet(
        logits, reg, anchors[0].numpy(), level_sizes, sizes, score_threshold=thr, iou_threshold=iou, max_det=max_det,
        topk_candidates=topk,
    )
    assert sum(len(r.scores) for r in ours) > 0
    for i, (r, o) in enumerate(zip(ours, ref)):
        sig = torch.sigmoid(torch.from_numpy(logits[i])).numpy()
        check_rows(r, o, index[i], score_ulp=S_SIGMOID, box_ulp=BOX_ULP, thr=thr, near=near_function(sig, thr, S_SIGMOID))


def test_decode_retinanet_a_level_above_the_topk_cut_and_an_empty_image(models):
    rng = np.random.default_rng(2)
    sizes = [(480, 640), (480, 640)]
    anchors, level_sizes, logits, reg = make_retina(rng, sizes, (480, 640), level_shift=-2.0)
    logits[1] = -30.0  # the second image has no candidate
    ref, index = retina_reference(models["retina"], anchors, level_sizes, logits, reg, sizes, 0.05, 0.5, 300, 1000)
    ours = fpp.decode_retinanet(logits, reg, anchors[0].numpy(), level_sizes, sizes)
    assert len(ours[1].scores) == 0 and len(ours[0].scores) > 0
    sig = torch.sigmoid(torch.from_numpy(logits[0])).numpy()
    check_rows(ours[0], ref[0], index[0], score_ulp=S_SIGMOID, box_ulp=BOX_ULP, thr=0.05,
               near=near_function(sig, 0.05, S_SIGMOID))


def test_decode_retinanet_original_sizes_equal_resize_boxes(models):
    """`original_sizes=` applies torchvision's `resize_boxes` to our boxes: bit for bit the reference's function."""
    rng = np.random.default_rng(3)
    sizes, originals = [(480, 640)], [(720, 960)]
    anchors, level_sizes, logits, reg = make_retina(rng, sizes, (480, 640))
    plain = fpp.decode_retinanet(logits, reg, anchors[0].numpy(), level_sizes, sizes)[0]
    (ours,) = fpp.decode_retinanet(logits, reg, anchors[0].numpy(), level_sizes, sizes, original_sizes=originals)
    want = resize_reference(models["retina"], torch.from_numpy(plain.boxes), sizes[0], originals[0]).numpy()
    assert len(plain.scores) > 0 and np.array_equal(ours.boxes, want)


# ---------------------------------------------------------------------------------------------------------------
# FCOS


def make_fcos(rng, images, padded, c=91):
    gen = AnchorGenerator(((8,), (16,), (32,), (64,), (128,)), ((1.0,),) * 5)
    features = feature_sizes(padded, (8, 16, 32, 64, 128))
    anchors = reference_anchors(gen, padded, features, len(images))
    level_sizes = [h * w for h, w in features]
    n = sum(level_sizes)
    logits = rng.normal(-2.6, 1.6, (len(images), n, c)).astype(np.float32)
    ctr = rng.normal(0.0, 1.2, (len(images), n, 1)).astype(np.float32)
    reg = (rng.random((len(images), n, 4)) * 3.0 + 0.3).astype(np.float32)
    return anchors, level_sizes, logits, ctr, reg


def fcos_reference(model, anchors, level_sizes, logits, ctr, reg, images, thr, iou, max_det, topk):
    model.score_thresh, model.nms_thresh, model.detections_per_img, model.topk_candidates = thr, iou, max_det, topk
    head = {
        "cls_logits": list(torch.from_numpy(logits).split(level_sizes, 1)),
        "bbox_regression": list(torch.from_numpy(reg).split(level_sizes, 1)),
        "bbox_ctrness": list(torch.from_numpy(ctr).split(level_sizes, 1)),
    }
    per_image_anchors = [list(a.split(level_sizes, 0)) for a in anchors]
    out = model.postprocess_detections(head, per_image_anchors, images)
    index = []
    for i, shape in enumerate(images):
        rows, boxes_all, scores_all, labels_all, offset = [], [], [], [], 0
        for lg, rg, ct, an in zip(head["cls_logits"], head["bbox_regression"], head["bbox_ctrness"], per_image_anchors[i]):
            s = torch.sqrt(torch.sigmoid(lg[i]) * torch.sigmoid(ct[i])).flatten()
            keep = s > thr
            s = s[keep]
            top = torch.where(keep)[0]
            s, idx = s.topk(min(topk, top.numel()))
            top = top[idx]
            a_idx = torch.div(top, lg.shape[-1], rounding_mode="floor")
            b = model.box_coder.decode(rg[i][a_idx], an[a_idx])
            boxes_all.append(box_ops.clip_boxes_to_image(b, shape))
            scores_all.append(s)
            labels_all.append(top % lg.shape[-1])
            rows.append(a_idx + offset)
            offset += lg.shape[1]
        keep = box_ops.batched_nms(torch.cat(boxes_all), torch.cat(scores_all), torch.cat(labels_all), iou)[:max_det]
        index.append(torch.cat(rows)[keep].numpy())
    return out, index


@pytest.mark.parametrize("opts", [{}, {"score_threshold": 0.4}, {"iou_threshold": 0.4, "max_det": 25}, {"topk_candidates": 80}], ids=str)
@pytest.mark.parametrize("sizes", [[(480, 640)], [(480, 640), (352, 512)]])
def test_decode_fcos_matches_torchvision(models, sizes, opts):
    rng = np.random.default_rng(4)
    anchors, level_sizes, logits, ctr, reg = make_fcos(rng, sizes, (480, 640))
    thr, iou = opts.get("score_threshold", 0.2), opts.get("iou_threshold", 0.6)
    max_det, topk = opts.get("max_det", 100), opts.get("topk_candidates", 1000)
    ref, index = fcos_reference(models["fcos"], anchors, level_sizes, logits, ctr, reg, sizes, thr, iou, max_det, topk)
    ours = fpp.decode_fcos(
        logits, reg, ctr, anchors[0].numpy(), level_sizes, sizes, score_threshold=thr, iou_threshold=iou,
        max_det=max_det, topk_candidates=topk,
    )
    assert sum(len(r.scores) for r in ours) > 0
    for i, (r, o) in enumerate(zip(ours, ref)):
        sc = torch.sqrt(torch.sigmoid(torch.from_numpy(logits[i])) * torch.sigmoid(torch.from_numpy(ctr[i]))).numpy()
        check_rows(r, o, index[i], score_ulp=S_FCOS, box_ulp=0, thr=thr, near=near_function(sc, thr, S_FCOS))


# ---------------------------------------------------------------------------------------------------------------
# SSD


def make_ssd(rng, count, c=91):
    gen = DefaultBoxGenerator(
        [[2], [2, 3], [2, 3], [2, 3], [2], [2]], scales=[0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05],
        steps=[8, 16, 32, 64, 100, 300],
    )
    features = [(38, 38), (19, 19), (10, 10), (5, 5), (3, 3), (1, 1)]
    anchors = reference_anchors(gen, (300, 300), features, count)
    n = anchors[0].shape[0]
    logits = rng.normal(-3.0, 1.8, (count, n, c)).astype(np.float32)
    reg = rng.normal(0, 0.5, (count, n, 4)).astype(np.float32)
    return anchors, logits, reg


def ssd_reference(model, anchors, logits, reg, images, thr, iou, max_det, topk):
    model.score_thresh, model.nms_thresh, model.detections_per_img, model.topk_candidates = thr, iou, max_det, topk
    out = model.postprocess_detections(
        {"bbox_regression": torch.from_numpy(reg), "cls_logits": torch.from_numpy(logits)}, list(anchors), images
    )
    prob = torch.softmax(torch.from_numpy(logits), -1)
    index = []
    for i, shape in enumerate(images):
        boxes = box_ops.clip_boxes_to_image(model.box_coder.decode_single(torch.from_numpy(reg[i]), anchors[i]), shape)
        rows, scores_all, labels_all = [], [], []
        for label in range(1, logits.shape[-1]):
            sc = prob[i][:, label]
            keep = sc > thr
            idxs = torch.where(keep)[0]
            s = sc[keep]
            s, order = s.topk(min(topk, s.numel()))
            rows.append(idxs[order])
            scores_all.append(s)
            labels_all.append(torch.full_like(s, label, dtype=torch.int64))
        rows, scores_all, labels_all = torch.cat(rows), torch.cat(scores_all), torch.cat(labels_all)
        keep = box_ops.batched_nms(boxes[rows], scores_all, labels_all, iou)[:max_det]
        index.append(rows[keep].numpy())
    return out, index


@pytest.mark.parametrize("opts", [{}, {"score_threshold": 0.2}, {"iou_threshold": 0.3, "max_det": 30}, {"topk_candidates": 40}], ids=str)
@pytest.mark.parametrize("sizes", [[(300, 300)], [(300, 300), (280, 290)]])
def test_decode_ssd_matches_torchvision(models, sizes, opts):
    rng = np.random.default_rng(5)
    anchors, logits, reg = make_ssd(rng, len(sizes))
    thr, iou = opts.get("score_threshold", 0.01), opts.get("iou_threshold", 0.45)
    max_det, topk = opts.get("max_det", 200), opts.get("topk_candidates", 400)
    ref, index = ssd_reference(models["ssd"], anchors, logits, reg, sizes, thr, iou, max_det, topk)
    ours = fpp.decode_ssd(
        logits, reg, anchors[0].numpy(), sizes, score_threshold=thr, iou_threshold=iou, max_det=max_det,
        topk_candidates=topk,
    )
    assert sum(len(r.scores) for r in ours) > 0
    for i, (r, o) in enumerate(zip(ours, ref)):
        prob = torch.softmax(torch.from_numpy(logits[i]), -1).numpy()
        check_rows(r, o, index[i], score_ulp=S_SOFTMAX, box_ulp=BOX_ULP, thr=thr,
                   near=near_function(prob[:, 1:], thr, S_SOFTMAX))


# ---------------------------------------------------------------------------------------------------------------
# Faster R-CNN


def make_faster(rng, counts, c=91):
    proposals = []
    for n in counts:
        xy = rng.random((n, 2), dtype=np.float32) * 400
        wh = rng.random((n, 2), dtype=np.float32) * 160 + 12
        proposals.append(np.concatenate([xy, xy + wh], 1).astype(np.float32))
    total = sum(counts)
    logits = rng.normal(-1.0, 2.4, (total, c)).astype(np.float32)
    reg = rng.normal(0, 0.8, (total, 4 * c)).astype(np.float32)
    return proposals, logits, reg


def faster_reference(model, proposals, logits, reg, images, thr, iou, max_det):
    rh = model.roi_heads
    rh.score_thresh, rh.nms_thresh, rh.detections_per_img = thr, iou, max_det
    props = [torch.from_numpy(p) for p in proposals]
    boxes, scores, labels = rh.postprocess_detections(torch.from_numpy(logits), torch.from_numpy(reg), props, images)
    # oracle for the source proposal rows
    index = []
    pred_boxes = rh.box_coder.decode(torch.from_numpy(reg), props)
    prob = torch.softmax(torch.from_numpy(logits), -1)
    start = 0
    for p, shape in zip(props, images):
        n = p.shape[0]
        b = box_ops.clip_boxes_to_image(pred_boxes[start : start + n], shape)[:, 1:].reshape(-1, 4)
        s = prob[start : start + n][:, 1:].reshape(-1)
        lab = torch.arange(logits.shape[-1]).view(1, -1).expand(n, -1)[:, 1:].reshape(-1)
        inds = torch.where(s > thr)[0]
        b, s, lab = b[inds], s[inds], lab[inds]
        k1 = box_ops.remove_small_boxes(b, 1e-2)
        inds, b, s, lab = inds[k1], b[k1], s[k1], lab[k1]
        k2 = box_ops.batched_nms(b, s, lab, iou)[:max_det]
        index.append((inds[k2] // (logits.shape[-1] - 1)).numpy())
        start += n
    return [{"boxes": b, "scores": s, "labels": l} for b, s, l in zip(boxes, scores, labels)], index


@pytest.mark.parametrize("opts", [{}, {"score_threshold": 0.3}, {"iou_threshold": 0.3, "max_det": 20}], ids=str)
@pytest.mark.parametrize("counts", [[1000], [300, 1000], [0, 500], [1], [1000, 1000]])
def test_decode_faster_rcnn_matches_torchvision(models, counts, opts):
    rng = np.random.default_rng(6)
    sizes = [(600 - 40 * i, 800 - 60 * i) for i in range(len(counts))]
    proposals, logits, reg = make_faster(rng, counts)
    thr, iou, max_det = opts.get("score_threshold", 0.05), opts.get("iou_threshold", 0.5), opts.get("max_det", 100)
    ref, index = faster_reference(models["faster"], proposals, logits, reg, sizes, thr, iou, max_det)
    ours = fpp.decode_faster_rcnn(
        logits, reg, proposals, sizes, score_threshold=thr, iou_threshold=iou, max_det=max_det
    )
    assert sum(len(r.scores) for r in ours) > 0 or sum(counts) < 10
    start = 0
    for i, (r, o) in enumerate(zip(ours, ref)):
        n = counts[i]
        prob = torch.softmax(torch.from_numpy(logits[start : start + n]), -1).numpy()
        check_rows(r, o, index[i], score_ulp=S_SOFTMAX, box_ulp=BOX_ULP, thr=thr,
                   near=near_function(prob[:, 1:], thr, S_SOFTMAX))
        start += n
    if 0 in counts:
        assert len(ours[counts.index(0)].scores) == 0


def test_decode_faster_rcnn_original_sizes_match_postprocess(models):
    rng = np.random.default_rng(7)
    proposals, logits, reg = make_faster(rng, [400])
    sizes, originals = [(600, 800)], [(480, 640)]
    plain = fpp.decode_faster_rcnn(logits, reg, proposals, sizes)[0]
    (ours,) = fpp.decode_faster_rcnn(logits, reg, proposals, sizes, original_sizes=originals)
    want = resize_reference(models["faster"], torch.from_numpy(plain.boxes), sizes[0], originals[0]).numpy()
    assert len(plain.scores) > 0 and np.array_equal(ours.boxes, want)


# ---------------------------------------------------------------------------------------------------------------
# Tied scores (INT8-like logits). torch's topk and sort order on ties is undefined and FastPiPo's is ascending index, so
# the rows can differ where scores tie. What must hold: the same number of rows, the same score sequence (within the
# activation bound), and most rows identical.

MIN_COMMON = 0.7  # measured: 0.78 (RetinaNet, logits rounded to 1/4) to 1.0


def tie_check(ours, ref, index, score_ulp):
    ok = {(int(i), int(c)) for i, c in zip(ours.index, ours.class_ids)}
    rk = {(int(i), int(c)) for i, c in zip(index, ref["labels"].numpy())}
    assert len(ours.scores) == len(ref["scores"]) > 0
    assert np.all(ulp_distance(ours.scores, ref["scores"].numpy()) <= score_ulp), "score sequence"
    share = len(ok & rk) / len(rk)
    print(f"tied scores: {len(ok & rk)} of {len(rk)} rows identical")
    assert share >= MIN_COMMON


@pytest.mark.parametrize("levels", [4, 16])
def test_tied_scores_retinanet(models, levels):
    rng = np.random.default_rng(11)
    sizes = [(480, 640)]
    anchors, ls, logits, reg = make_retina(rng, sizes, (480, 640), level_shift=-2.5)
    logits = (np.round(logits * levels) / levels).astype(np.float32)
    ref, index = retina_reference(models["retina"], anchors, ls, logits, reg, sizes, 0.05, 0.5, 300, 1000)
    tie_check(fpp.decode_retinanet(logits, reg, anchors[0].numpy(), ls, sizes)[0], ref[0], index[0], S_SIGMOID)


@pytest.mark.parametrize("levels", [4, 16])
def test_tied_scores_fcos(models, levels):
    rng = np.random.default_rng(11)
    sizes = [(480, 640)]
    anchors, ls, logits, ctr, reg = make_fcos(rng, sizes, (480, 640))
    logits, ctr = (np.round(a * levels) / levels for a in (logits, ctr))
    logits, ctr = logits.astype(np.float32), ctr.astype(np.float32)
    ref, index = fcos_reference(models["fcos"], anchors, ls, logits, ctr, reg, sizes, 0.2, 0.6, 100, 1000)
    tie_check(fpp.decode_fcos(logits, reg, ctr, anchors[0].numpy(), ls, sizes)[0], ref[0], index[0], S_FCOS)


@pytest.mark.parametrize("levels", [4, 16])
def test_tied_scores_ssd(models, levels):
    rng = np.random.default_rng(11)
    anchors, logits, reg = make_ssd(rng, 1)
    logits = (np.round(logits * levels) / levels).astype(np.float32)
    ref, index = ssd_reference(models["ssd"], anchors, logits, reg, [(300, 300)], 0.01, 0.45, 200, 400)
    tie_check(fpp.decode_ssd(logits, reg, anchors[0].numpy(), [(300, 300)])[0], ref[0], index[0], S_SOFTMAX)


@pytest.mark.parametrize("levels", [4, 16])
def test_tied_scores_faster_rcnn(models, levels):
    rng = np.random.default_rng(11)
    proposals, logits, reg = make_faster(rng, [1000])
    logits = (np.round(logits * levels) / levels).astype(np.float32)
    ref, index = faster_reference(models["faster"], proposals, logits, reg, [(600, 800)], 0.05, 0.5, 100)
    tie_check(fpp.decode_faster_rcnn(logits, reg, proposals, [(600, 800)])[0], ref[0], index[0], S_SOFTMAX)
