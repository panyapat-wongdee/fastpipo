"""Golden: the test shim ``ultralytics_shim`` (FastPiPo's merge behind Ultralytics' payload format and ``register()``)
against Ultralytics 8.4.222: payloads, ``Results.merge_tiles`` with ``_loose``, ``model.predict`` and ``model.val``."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
ultralytics = pytest.importorskip("ultralytics")
tile_windows = pytest.importorskip("ultralytics.data.utils").tile_windows

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpipo as fpp  # noqa: E402
from benchmarks.harness import ultralytics_shim as fpu  # noqa: E402
from benchmarks.harness import ultralytics_payloads as utr  # noqa: E402


def _copy(pls):
    return [dict(p) for p in pls]


def _same(a, b, path="payload"):
    """Assert two payload values are equal, with equal dtype and device."""
    if isinstance(a, dict):
        assert list(a) == list(b), (path, list(a), list(b))
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.device == b.device and a.shape == b.shape, (path, a.dtype, b.dtype)
        assert torch.equal(a, b) or (a.is_floating_point() and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))), path
    else:
        assert a == b, path


def _scene(shape, tile, overlap, kind, dtype, seed, n_objects, classes=5, extra=False):
    rng = np.random.default_rng(seed)
    windows = tile_windows(shape, tile, overlap)
    pls = utr.payloads(rng, windows, shape, n_objects=n_objects, kind=kind, dtype=dtype, classes=classes)
    if extra:
        for p in pls:
            p["feats"] = torch.arange(len(p["bboxes"]) * 3, dtype=torch.float32).view(-1, 3) + float(len(p["bboxes"]))
    return windows, pls


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape, tile, overlap", [((700, 1000), 320, 0.2), ((2160, 3840), 640, 0.2), ((1100, 1500), 640, 0.5)])
@pytest.mark.parametrize("agnostic", [False, True], ids=["per_class", "agnostic"])
def test_payload_xyxy(dtype, shape, tile, overlap, agnostic):
    from ultralytics.utils.ops import merge_tiles

    windows, pls = _scene(shape, tile, overlap, "xyxy", dtype, seed=1, n_objects=60 if shape[0] < 1000 else 300, extra=True)
    ref = merge_tiles(_copy(pls), windows, shape, 0.7, agnostic, 300)
    got = fpu.merge_tiles_payloads(_copy(pls), windows, shape, 0.7, agnostic, 300)
    _same(got, ref)
    assert got["conf"].dtype == dtype and len(got["tag"]) > 0


def test_payload_float16_offset():
    # on a 3840-px image fp16(9) * 7681 is inf: the reference keeps those classes apart from everything else
    from ultralytics.utils.ops import merge_tiles

    shape = (2160, 3840)
    windows, pls = _scene(shape, 640, 0.2, "xyxy", torch.float16, seed=2, n_objects=400, classes=80)
    assert torch.cat([p["cls"] for p in pls]).max() >= 9
    ref = merge_tiles(_copy(pls), windows, shape, 0.7, False, 300)
    got = fpu.merge_tiles_payloads(_copy(pls), windows, shape, 0.7, False, 300)
    _same(got, ref)
    # the float32 rule gives a different answer here, so the golden would catch a float32 shortcut
    flat = utr.flatten(pls, windows)
    plain = fpp.merge_tiles(flat["boxes"], flat["scores"], flat["class_ids"], tile_counts=flat["tile_counts"],
                            tiles=fpp.tile_grid(shape, 640, semantics="ultralytics"))
    assert not np.array_equal(flat["tag"][plain.keep], ref["tag"].numpy())


@pytest.mark.parametrize("shape, tile, overlap", [((700, 1000), 320, 0.2), ((1100, 1500), 640, 0.5)])
@pytest.mark.parametrize("agnostic", [False, True], ids=["per_class", "agnostic"])
def test_payload_xywhr(shape, tile, overlap, agnostic):
    from ultralytics.utils.ops import merge_tiles

    windows, pls = _scene(shape, tile, overlap, "xywhr", torch.float32, seed=3, n_objects=40, extra=True)
    ref = merge_tiles(_copy(pls), windows, shape, 0.7, agnostic, 300)
    got = fpu.merge_tiles_payloads(_copy(pls), windows, shape, 0.7, agnostic, 300)
    flat = utr.flatten(pls, windows)
    near = utr.near_xywhr(flat, windows, shape, 0.7, agnostic)
    ours = types_result(got, flat)
    utr.compare(ours, ref, flat, rotated=True, near=near)
    assert got["bboxes"].shape[1] == 5 and got["feats"].shape[0] == len(got["tag"])


def types_result(got, flat):
    """A MergeResult-like view of an adapter payload for ``utr.compare`` (rows located through the tags)."""
    row = {int(t): i for i, t in enumerate(flat["tag"])}
    keep = np.array([row[int(t)] for t in got["tag"]], np.int64)
    return type("R", (), {"keep": keep, "boxes": got["bboxes"].numpy(), "scores": got["conf"].numpy(),
                          "class_ids": got["cls"].numpy().astype(np.int64), "keypoints": None})()


@pytest.mark.parametrize("shape, tile, overlap", [((700, 1000), 320, 0.2), ((2160, 3840), 640, 0.2)])
def test_payload_pose(shape, tile, overlap):
    from ultralytics.utils.ops import merge_tiles

    windows, pls = _scene(shape, tile, overlap, "pose", torch.float32, seed=4, n_objects=50)
    for dtype in (torch.float32, torch.float16, torch.float64):
        cast = [{**p, "keypoints": p["keypoints"].to(dtype)} for p in pls]
        ref = merge_tiles(_copy(cast), windows, shape, 0.7, False, 300)
        got = fpu.merge_tiles_payloads(_copy(cast), windows, shape, 0.7, False, 300)
        _same(got, ref)
        assert got["keypoints"].dtype == dtype


@pytest.mark.parametrize("shape, tile, overlap", [((700, 1000), 320, 0.2), ((1100, 1500), 640, 0.5)])
def test_payload_dense_masks(shape, tile, overlap):
    from ultralytics.utils.ops import merge_tiles

    windows, pls = _scene(shape, tile, overlap, "seg_dense", torch.float32, seed=5, n_objects=30)
    ref = merge_tiles(_copy(pls), windows, shape, 0.7, False, 300)
    got = fpu.merge_tiles_payloads(_copy(pls), windows, shape, 0.7, False, 300)
    _same(got, ref)


@pytest.mark.parametrize("stride", [2, 4])
def test_payload_box_local_masks(stride):
    from ultralytics.utils.ops import merge_tiles

    shape, tile = (700, 1000), 320
    windows, pls = _scene(shape, tile, 0.2, "xyxy", torch.float32, seed=6, n_objects=50)
    rng = np.random.default_rng(0)
    for p, (x1, y1, x2, y2) in zip(pls, windows):
        n = len(p["bboxes"])
        h, w = -(-(y2 - y1) // stride), -(-(x2 - x1) // stride)
        rows = torch.zeros(n, 6, dtype=torch.long)
        rows[:, 2], rows[:, 3], rows[:, 5] = w, h, torch.arange(n)
        p["masks"] = (rows, [torch.as_tensor(rng.random((n, h, w)) > 0.5)], (h, w))
    ref = merge_tiles(_copy(pls), windows, shape, 0.7, False, 300)
    got = fpu.merge_tiles_payloads(_copy(pls), windows, shape, 0.7, False, 300)
    _same(got, ref)
    assert got["masks"][2] == (-(-shape[0] // stride), -(-shape[1] // stride))


def test_payload_probs_and_dense_keys():
    from ultralytics.utils.ops import merge_tiles

    rng = np.random.default_rng(7)
    windows = tile_windows((700, 1000), 320, 0.2)
    probs = [{"probs": torch.from_numpy(rng.random(80, dtype=np.float32))} for _ in windows]
    _same(fpu.merge_tiles_payloads(_copy(probs), windows, (700, 1000), 0.7, False, 300),
          merge_tiles(_copy(probs), windows, (700, 1000), 0.7, False, 300))
    for key, dtype in (("semantic_mask", torch.int32), ("depth", torch.float32), ("depth", torch.float16)):
        maps = [{key: (torch.randint(0, 9, (y2 - y1, x2 - x1)).to(dtype) if key == "semantic_mask"
                        else torch.rand(y2 - y1, x2 - x1).to(dtype))} for x1, y1, x2, y2 in windows]
        _same(fpu.merge_tiles_payloads(_copy(maps), windows, (700, 1000), 0.7, False, 300),
              merge_tiles(_copy(maps), windows, (700, 1000), 0.7, False, 300))


def test_pass_through_returns_the_payload():
    windows = tile_windows((100, 200), 640, 0.2)
    pl = {"bboxes": torch.tensor([[1.0, 2, 30, 40]]), "conf": torch.tensor([0.9]), "cls": torch.tensor([0.0])}
    assert fpu.merge_tiles_payloads([pl], windows, (100, 200), 0.7, False, 1) is pl


def test_register_makes_ultralytics_use_fastpipo():
    from ultralytics.utils import ops

    reference = ops.merge_tiles
    try:
        assert fpu.register() is reference
        assert ops.merge_tiles is fpu.merge_tiles_payloads
    finally:
        fpu.unregister()
    assert ops.merge_tiles is reference


# ---- end to end: model.predict(tile=...) and model.val(tile=...) with and without register() ----

MODELS = ["yolo26n.yaml", "yolo26n-pose.yaml", "yolo26n-seg.yaml", "yolo26n-sem.yaml",
          "yolo26n-depth.yaml", "yolo26n-cls.yaml"]
KEYS = ("boxes", "obb", "keypoints", "masks", "semantic_mask", "depth", "probs")


def _model(name, boost=5.0):
    """A YOLO model from the 8.4.222 YAML with seeded random weights; class biases are raised so that heads emit
    detections at conf=0.001 (the random class logits would otherwise stay below it)."""
    import re

    from ultralytics import YOLO

    torch.manual_seed(0)
    model = YOLO(name)
    with torch.no_grad():
        for n, p in model.model.named_parameters():
            if re.search(r"cv3\.\d\.2\.bias$", n):
                p.add_(boost)
            if re.search(r"(cv2|cv3|cv4)\.\d\.2\.weight$", n):  # zero-initialised heads emit one constant box
                p.add_(torch.randn_like(p) * 0.2)
    return model


def _image(seed=0, shape=(1000, 1500)):
    """Random 20-px blocks: structure at every scale, so that anchors get different scores (pure noise does not)."""
    rng = np.random.default_rng(seed)
    small = rng.random((shape[0] // 20 + 1, shape[1] // 20 + 1, 3))
    big = np.kron(small, np.ones((20, 20, 1)))[: shape[0], : shape[1]]
    return (big * 255).astype(np.uint8)


def _equal_results(a, b):
    for key in KEYS:
        x, y = getattr(a, key), getattr(b, key)
        assert (x is None) == (y is None), key
        if x is not None:
            assert x.data.dtype == y.data.dtype and x.data.shape == y.data.shape, key
            assert torch.equal(x.data, y.data), key


@pytest.fixture
def restore():
    yield
    fpu.unregister()


@pytest.mark.parametrize("name", MODELS)
def test_predict_tiled_with_and_without_register(name, restore, monkeypatch):
    monkeypatch.setenv("YOLO_OFFLINE", "1")
    model = _model(name)
    img = _image()
    kw = dict(tile=640, conf=0.001, verbose=False, device="cpu")
    ref = model.predict(img, **kw)[0]
    calls = []
    real = fpu.merge_tiles_payloads
    monkeypatch.setattr(fpu, "merge_tiles_payloads", lambda *a, **k: calls.append(1) or real(*a, **k))
    fpu.register()
    got = model.predict(img, **kw)[0]
    fpu.unregister()
    assert calls, "the tiled predict must have merged through the adapter"
    _equal_results(got, ref)
    if name in ("yolo26n.yaml", "yolo26n-pose.yaml", "yolo26n-seg.yaml"):
        assert len(ref) > 0, "the model must produce detections for the comparison to mean anything"


def test_results_merge_tiles_with_loose_alternatives(restore):
    from ultralytics.engine.results import Results

    shape, windows = (700, 1000), tile_windows((700, 1000), 320, 0.2)
    rng = np.random.default_rng(1)
    pls = utr.payloads(rng, windows, shape, n_objects=60, classes=5)
    loose = utr.payloads(rng, windows, shape, n_objects=90, classes=5)

    def results():
        out = []
        for p, q in zip(pls, loose):
            def res(pl):
                rows = torch.cat([pl["bboxes"], pl["conf"][:, None], pl["cls"][:, None]], 1)
                return Results(np.zeros((320, 320, 3), np.uint8), path="x.jpg", names={i: str(i) for i in range(5)}, boxes=rows)

            r = res(p)
            r._loose = (res(q), 0.25)
            out.append(r)
        return out

    img = np.zeros((*shape, 3), np.uint8)
    ref = Results.merge_tiles(results(), windows, img, 0.7, False, 300)
    fpu.register()
    got = Results.merge_tiles(results(), windows, img, 0.7, False, 300)
    fpu.unregister()
    assert torch.equal(got.boxes.data, ref.boxes.data) and len(ref) > 0
    assert torch.equal(got._loose[0].boxes.data, ref._loose[0].boxes.data) and got._loose[1] == ref._loose[1]
    assert not torch.equal(got.boxes.data, got._loose[0].boxes.data)


def test_results_merge_tiles_obb(restore):
    # a randomly initialised OBB head emits one constant box, so the OBB path goes through Results.merge_tiles
    from ultralytics.engine.results import Results

    shape, windows = (700, 1000), tile_windows((700, 1000), 320, 0.2)
    pls = utr.payloads(np.random.default_rng(2), windows, shape, n_objects=40, kind="xywhr", classes=5)

    def results():
        return [
            Results(np.zeros((320, 320, 3), np.uint8), path="x.jpg", names={i: str(i) for i in range(5)},
                    obb=torch.cat([p["bboxes"], p["conf"][:, None], p["cls"][:, None]], 1))
            for p in pls
        ]

    img = np.zeros((*shape, 3), np.uint8)
    ref = Results.merge_tiles(results(), windows, img, 0.7, False, 300)
    fpu.register()
    got = Results.merge_tiles(results(), windows, img, 0.7, False, 300)
    fpu.unregister()
    flat = utr.flatten(pls, windows)
    near = utr.near_xywhr(flat, windows, shape, 0.7, False)
    as_rows = lambda r: {"bboxes": r.obb.data[:, :5], "conf": r.obb.data[:, 5], "cls": r.obb.data[:, 6]}  # noqa: E731
    # a tag is not carried by Results: rows are matched by their (shifted) box instead
    shift = np.zeros((len(flat["boxes"]), 5), np.float32)
    shift[:, :2] = np.repeat(np.asarray(windows, np.float32)[:, :2], flat["tile_counts"], axis=0)
    key = {tuple((b + o).tolist()): int(t) for b, o, t in zip(flat["boxes"].astype(np.float32), shift, flat["tag"])}
    ref_tags = torch.tensor([key[tuple(b.tolist())] for b in as_rows(ref)["bboxes"].numpy()])
    got_tags = torch.tensor([key[tuple(b.tolist())] for b in as_rows(got)["bboxes"].numpy()])
    ref_d = {**as_rows(ref), "tag": ref_tags}
    got_flat = types_result({"tag": got_tags, "bboxes": as_rows(got)["bboxes"], "conf": as_rows(got)["conf"], "cls": as_rows(got)["cls"]}, flat)
    utr.compare(got_flat, ref_d, flat, rotated=True, near=near)
    assert len(ref.obb) > 0


def test_val_tiled_with_and_without_register(tmp_path, restore, monkeypatch):
    import cv2

    monkeypatch.setenv("YOLO_OFFLINE", "1")
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        for i in range(2):
            cv2.imwrite(str(tmp_path / "images" / split / f"{i}.jpg"), _image(seed=i, shape=(900, 1400)))
            (tmp_path / "labels" / split / f"{i}.txt").write_text("0 0.5 0.5 0.2 0.3\n1 0.2 0.3 0.1 0.1\n")
    (tmp_path / "data.yaml").write_text(
        f"path: {tmp_path}\ntrain: images/train\nval: images/val\nnames:\n  0: a\n  1: b\n"
    )
    model = _model("yolo26n.yaml")
    kw = dict(data=str(tmp_path / "data.yaml"), tile=640, batch=1, imgsz=640, device="cpu", conf=0.001, plots=False,
              workers=0, verbose=False, project=str(tmp_path / "runs"), exist_ok=True)
    ref = model.val(name="ref", **kw)
    calls = []
    real = fpu.merge_tiles_payloads
    monkeypatch.setattr(fpu, "merge_tiles_payloads", lambda *a, **k: calls.append(1) or real(*a, **k))
    fpu.register()
    got = model.val(name="got", **kw)
    fpu.unregister()
    assert len(calls) >= 2, "validation must have merged tiles through the adapter"
    assert ref.results_dict == got.results_dict


# ---- review findings: inputs where the adapter must still return what Ultralytics returns ----


def test_non_finite_values_fall_back_to_the_reference(restore):
    from ultralytics.utils import ops

    shape = (700, 1000)
    windows = tile_windows(shape, 320, 0.2)
    pls = utr.payloads(np.random.default_rng(8), windows, shape, n_objects=40)
    pls[1]["bboxes"][0, 0] = float("nan")
    pls[2]["conf"][0] = float("inf")
    reference = ops.merge_tiles
    fpu.register()
    try:
        got = ops.merge_tiles(_copy(pls), windows, shape, 0.7, False, 300)
    finally:
        fpu.unregister()
    _same(got, reference(_copy(pls), windows, shape, 0.7, False, 300))
    with pytest.raises(ValueError, match="NaN or inf"):
        fpu.merge_tiles_payloads(_copy(pls), windows, shape, 0.7, False, 300)


def test_max_det_zero_is_empty_like_the_reference():
    from ultralytics.utils.ops import merge_tiles

    shape = (700, 1000)
    windows = tile_windows(shape, 320, 0.2)
    pls = utr.payloads(np.random.default_rng(9), windows, shape, n_objects=40)
    _same(fpu.merge_tiles_payloads(_copy(pls), windows, shape, 0.7, False, 0),
          merge_tiles(_copy(pls), windows, shape, 0.7, False, 0))


def test_bfloat16_maps_fall_back_to_the_reference(restore):
    from ultralytics.utils import ops

    shape = (300, 600)
    windows = tile_windows(shape, 320, 0.2)
    maps = [{"depth": torch.rand(y2 - y1, x2 - x1).to(torch.bfloat16)} for x1, y1, x2, y2 in windows]
    reference = ops.merge_tiles
    fpu.register()
    try:
        got = ops.merge_tiles(_copy(maps), windows, shape, 0.7, False, 300)
    finally:
        fpu.unregister()
    _same(got, reference(_copy(maps), windows, shape, 0.7, False, 300))


def test_register_again_after_a_manual_restore():
    from ultralytics.utils import ops

    reference = ops.merge_tiles
    try:
        fpu.register()
        ops.merge_tiles = reference  # someone restored it by hand
        assert fpu.register() is reference
        assert ops.merge_tiles is fpu.merge_tiles_payloads
    finally:
        fpu.unregister()
    assert ops.merge_tiles is reference


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("max_det", [1, 7, 300])
def test_edge_payloads(dtype, max_det):
    """Empty payloads among many windows, tied scores, integer class ids, a smaller max_det with fragments."""
    from ultralytics.utils.ops import merge_tiles

    shape = (700, 1000)
    windows = tile_windows(shape, 320, 0.5)
    rng = np.random.default_rng(10)
    pls = utr.payloads(rng, windows, shape, n_objects=120, dtype=dtype, min_visible=0.05)
    for p in pls[::3]:  # empty windows
        p.update(bboxes=p["bboxes"][:0], conf=p["conf"][:0], cls=p["cls"][:0], tag=p["tag"][:0])
    for p in pls:  # heavy ties
        p["conf"] = torch.round(p["conf"] * 8) / 8
    ref = merge_tiles(_copy(pls), windows, shape, 0.7, False, max_det)
    got = fpu.merge_tiles_payloads(_copy(pls), windows, shape, 0.7, False, max_det)
    # tied scores: torchvision and FastPiPo order them identically only when the kernel does; compare as sets then
    assert sorted(got["tag"].tolist()) == sorted(ref["tag"].tolist()) or max_det < 300
    assert got["bboxes"].dtype == ref["bboxes"].dtype and got["conf"].dtype == ref["conf"].dtype
    assert len(got["tag"]) == len(ref["tag"])


def test_inputs_are_not_mutated():
    shape = (700, 1000)
    windows = tile_windows(shape, 320, 0.2)
    pls = utr.payloads(np.random.default_rng(11), windows, shape, n_objects=40, kind="pose")
    before = [{k: v.clone() for k, v in p.items()} for p in pls]
    fpu.merge_tiles_payloads(pls, windows, shape, 0.7, False, 300)
    for a, b in zip(pls, before):
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_mixed_dense_and_box_local_masks():
    from ultralytics.utils.ops import merge_tiles

    shape, tile = (700, 1000), 320
    windows = tile_windows(shape, tile, 0.2)
    pls = utr.payloads(np.random.default_rng(12), windows, shape, n_objects=40, kind="seg_dense")
    for i, p in enumerate(pls):
        if i % 2:  # box-local, same stride 1
            n = len(p["bboxes"])
            th, tw = p["masks"].shape[1:]
            rows = torch.zeros(n, 6, dtype=torch.long)
            rows[:, 2], rows[:, 3], rows[:, 5] = tw, th, torch.arange(n)
            p["masks"] = (rows, [p["masks"]], (th, tw))
    _same(fpu.merge_tiles_payloads(_copy(pls), windows, shape, 0.7, False, 300),
          merge_tiles(_copy(pls), windows, shape, 0.7, False, 300))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device (the CPU golden-ml job skips it)")
def test_cuda_payloads_follow_torchvisions_cuda_nms():
    """Pairs whose IoU is within a few float32 ulps of the threshold: torchvision's CUDA kernel decides some of them
    differently from its CPU kernel. The adapter must return what Ultralytics returns on CUDA tensors."""
    from ultralytics.utils.ops import merge_tiles

    shape = (2000, 4000)
    windows = tile_windows(shape, 1000, 0.2)
    rng = np.random.default_rng(0)
    n = 1500
    x, y = rng.uniform(0, 600, n), rng.uniform(0, 600, n)
    w, h = rng.uniform(20, 300, n), rng.uniform(20, 300, n)
    a = np.stack([x, y, x + w, y + h], 1).astype(np.float32)
    w2 = (np.float32(0.7) * w.astype(np.float32)).astype(np.float32)
    w2 = (w2.view(np.int32) + rng.integers(-4, 5, n).astype(np.int32)).view(np.float32)
    b = np.stack([x, y, x + w2, y + h], 1).astype(np.float32)
    boxes = np.concatenate([a, b])  # pair i is rows i and n + i, 0.7 apart in IoU
    pls = [{"bboxes": torch.from_numpy(boxes), "conf": torch.from_numpy(np.concatenate([np.linspace(0.99, 0.5, n), np.linspace(0.49, 0.1, n)]).astype(np.float32)),
            "cls": torch.zeros(2 * n), "tag": torch.arange(2 * n)}]
    # one window holds everything (spread so that pairs do not overlap other pairs is not needed: NMS is per pair here)
    pls += [{"bboxes": torch.zeros(0, 4), "conf": torch.zeros(0), "cls": torch.zeros(0), "tag": torch.zeros(0, dtype=torch.long)} for _ in windows[1:]]
    cuda = [{k: v.cuda() for k, v in p.items()} for p in pls]
    ref = merge_tiles([dict(p) for p in cuda], windows, shape, 0.7, True, 5000)
    cpu_ref = merge_tiles([dict(p) for p in pls], windows, shape, 0.7, True, 5000)
    assert not torch.equal(ref["tag"].cpu(), cpu_ref["tag"]), "the scene must separate torchvision's CUDA and CPU kernels"
    got = fpu.merge_tiles_payloads([dict(p) for p in cuda], windows, shape, 0.7, True, 5000)
    _same(got, ref)
