"""Public-model detectors of the 3D and 1D fusion end-to-end benchmarks (ported from ``bench_v0_6.py``): the MONAI
``lung_nodule_ct_detection`` bundle on LUNA16 scans and ActionFormer on THUMOS14 features."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def torchscript_stand_ins() -> None:
    """torch 2.16 has no ``torch.jit.interface`` and ``torch.jit.script``, which MONAI 1.6.2 and ActionFormer use as
    decorators when they are imported: on two typing-only classes, and on the losses of the training. Without a stand-in
    the imports fail; nothing that is measured here was compiled by them."""
    import torch

    for name in ("interface", "script"):
        if not hasattr(torch.jit, name):
            setattr(torch.jit, name, lambda decorated: decorated)


def monai_bundle():
    """``monai.bundle``, also with a torch without TorchScript."""
    torchscript_stand_ins()
    import monai.bundle

    return monai.bundle


def load_luna_detector(bundle_dir, luna_dir, split_dir):
    """The bundle's detector, its checkpoint and its preprocessing (raw LUNA16 mhd input), built from inference.json."""
    import torch

    bundle = Path(bundle_dir)
    parser = monai_bundle().ConfigParser()
    parser.read_config(str(bundle / "configs" / "inference.json"))
    parser.update({
        "bundle_root": str(bundle),
        "whether_raw_luna16": True,
        "dataset_dir": str(luna_dir),
        "data_list_file_path": str(Path(split_dir) / "mhd_original" / "dataset_fold0.json"),
    })
    network = parser.get_parsed_content("network")
    state = torch.load(bundle / "models" / "model.pt", map_location="cpu", weights_only=False)
    network.load_state_dict(state["model"] if "model" in state else state)
    detector = parser.get_parsed_content("detector")
    parser.get_parsed_content("detector_ops")
    detector.eval()
    return parser, detector, parser.get_parsed_content("preprocessing"), parser.get_parsed_content("test_datalist")


def luna_pass_boxes(detector, volume, axes):
    """Boxes of one pass on `volume` flipped along `axes`, mapped back to the unflipped voxel frame and normalized by
    the volume size. Returns (n, 6) float32 `x1, y1, z1, x2, y2, z2` and (n,) float32 scores."""
    import torch

    shape = np.array(volume.shape[1:], dtype=np.float64)
    image = torch.flip(volume, [a + 1 for a in axes]) if axes else volume
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = detector([image])[0]
    boxes = out["box"].float().cpu().numpy().astype(np.float64)
    scores = out["label_scores"].float().cpu().numpy().astype(np.float32)
    for a in axes:  # the box [lo, hi] along a flipped axis was [S - hi, S - lo]
        lo, hi = boxes[:, a].copy(), boxes[:, 3 + a].copy()
        boxes[:, a], boxes[:, 3 + a] = shape[a] - hi, shape[a] - lo
    boxes = boxes / np.concatenate([shape, shape])
    return boxes.astype(np.float32), scores


LUNA_PASSES = [(), (0,), (1,), (2,)]  # the original and a flip along x, y and z


def luna_tta(detector, volume):
    lists = [luna_pass_boxes(detector, volume, axes) for axes in LUNA_PASSES]
    boxes = [b for b, _ in lists]
    scores = [s for _, s in lists]
    labels = [np.zeros(len(s), dtype=np.int64) for s in scores]
    return boxes, scores, labels


LUNA_CONFIGS = {"bundle_default": 0.02, "dense_0.001": 0.001}  # score_thresh of the detector's box selector


def set_luna_selector(detector, score_thresh):
    """The bundle's `detector_ops` box selector with another `score_thresh` (the other values are the bundle's)."""
    detector.set_box_selector_parameters(
        score_thresh=score_thresh, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300
    )


def luna_rank(cache_path, detector, preprocessing, datalist):
    """Raw TTA box count of every fold-0 validation scan for both selector settings (one set of passes at the lower
    threshold; the boxes of the default setting are those with a score of at least 0.02), cached."""
    import json

    cache = Path(cache_path)
    if cache.exists():
        return json.loads(cache.read_text())
    set_luna_selector(detector, min(LUNA_CONFIGS.values()))
    counts = {}
    for item in datalist:
        name = Path(item["image"]).name
        volume = preprocessing({"image": item["image"]})["image"].to("cuda")
        _, scores, _ = luna_tta(detector, volume)
        counts[name] = {key: int(sum((s >= thr).sum() for s in scores)) for key, thr in LUNA_CONFIGS.items()}
        print("rank", name, counts[name], flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(counts, indent=1))
    return counts


def load_actionformer(clone_dir, thumos_ckpt):
    """ActionFormer (THUMOS14, I3D) from its clone, with the pre-NMS candidates as the model output
    (`nms_method: none`), the checkpoint of the authors and the test split."""
    import torch
    import torch.nn as nn

    clone = Path(clone_dir)
    sys.path.insert(0, str(clone))
    sys.path.insert(0, str(clone / "libs" / "utils"))  # the compiled nms_1d_cpu extension
    cwd = Path.cwd()
    import os

    torchscript_stand_ins()
    os.chdir(clone)  # the config holds paths relative to the clone
    try:
        from libs.core import load_config
        from libs.datasets import make_data_loader, make_dataset
        from libs.modeling import make_meta_arch

        cfg = load_config(str(clone / "configs" / "thumos_i3d.yaml"))
        cfg["model"]["test_cfg"]["nms_method"] = "none"
        dataset = make_dataset(cfg["dataset_name"], False, cfg["val_split"], **cfg["dataset"])
        loader = make_data_loader(dataset, False, None, 1, 1)
        model = nn.DataParallel(make_meta_arch(cfg["model_name"], **cfg["model"]), device_ids=cfg["devices"])
        ckpt = torch.load(Path(thumos_ckpt), map_location="cuda:0", weights_only=False)
        model.load_state_dict(ckpt["state_dict_ema"])
        model.eval()
        videos = list(loader)
    finally:
        os.chdir(cwd)
    return cfg, model, videos


def af_candidates(model, video):
    """Pre-NMS candidates of one video: segments normalized by the duration, scores, labels (one model)."""
    import torch

    with torch.no_grad():
        out = model(video)[0]
    duration = float(video[0]["duration"])
    segs = out["segments"].numpy().astype(np.float64) / duration
    return [segs.astype(np.float32)], [out["scores"].numpy().astype(np.float32)], [out["labels"].numpy()]


def split_dir(datasplit_root) -> Path:
    """The directory of the LUNA16 data split that holds ``mhd_original/dataset_fold0.json``."""
    found = sorted(Path(datasplit_root).glob("**/mhd_original/dataset_fold0.json"))
    if not found:
        raise FileNotFoundError(f"no mhd_original/dataset_fold0.json under {datasplit_root}")
    return found[0].parent.parent


def prepare_actionformer(clone, features_root, checkpoint_root) -> Path:
    """Link the clone's ``data`` to the THUMOS14 features and build its C++ NMS extension once; return the checkpoint.

    The clone's configs hold paths relative to the clone (``./data/thumos``). The extension is built with the installed
    PyTorch (``python setup.py build_ext --inplace`` in ``libs/utils``), as ActionFormer's INSTALL.md says.
    """
    import subprocess

    clone = Path(clone)
    data = clone / "data"
    if not data.exists():
        data.symlink_to(Path(features_root).resolve(), target_is_directory=True)
    utils = clone / "libs" / "utils"
    if not list(utils.glob("nms_1d_cpu*.so")):
        subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=utils, check=True)
    ckpt = Path(checkpoint_root) / "pretrained" / "thumos_i3d_reproduce" / "epoch_034.pth.tar"
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    return ckpt


def luna_fold0_val(ctx) -> None:
    """Builder of ``luna16-fold0-val``: the 67 fold-0 validation scans (mhd and raw) copied out of ``subset0``."""
    import json
    import shutil

    spec_json = split_dir(ctx["inputs"]["luna16-datasplit"]) / "mhd_original" / "dataset_fold0.json"
    names = [item["image"] for item in json.loads(spec_json.read_text())["validation"]]
    subset = Path(ctx["inputs"]["luna16-subset0"]) / "subset0"
    for name in names:
        for suffix in (".mhd", ".raw"):
            shutil.copy2(subset / name.replace(".mhd", suffix), Path(ctx["out_dir"]) / name.replace(".mhd", suffix))


def luna_ranking(ctx) -> None:
    """Builder of ``luna16-ranking``: raw TTA box count of every fold-0 scan for both selector settings."""
    inputs = ctx["inputs"]
    bundle = Path(inputs["monai-lung-nodule-bundle"]) / "lung_nodule_ct_detection"
    _, detector, preprocessing, datalist = load_luna_detector(bundle, inputs["luna16-fold0-val"],
                                                              split_dir(inputs["luna16-datasplit"]))
    luna_rank(Path(ctx["out_dir"]) / "luna_rank_fold0.json", detector, preprocessing, datalist)
