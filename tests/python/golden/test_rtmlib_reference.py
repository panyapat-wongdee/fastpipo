"""rtmlib_reference.load() runs the pinned rtmlib pose helpers without installing rtmlib."""

import sys

import numpy as np

import rtmlib_reference


def test_loaded_helpers_run_and_leave_no_modules():
    rt = rtmlib_reference.load()
    center, scale = rt.pre_processings.bbox_xyxy2cs(np.array([[0.0, 0.0, 10.0, 20.0]], np.float32), padding=1.25)
    assert center.tolist() == [[5.0, 10.0]]
    assert scale.tolist() == [[12.5, 25.0]]
    locs, vals = rt.post_processings.get_simcc_maximum(np.eye(4, dtype=np.float32)[None, :, :], np.eye(4, dtype=np.float32)[None])
    assert locs.shape == (1, 4, 2) and vals.shape == (1, 4)
    assert not any(k == "rtmlib" or k.startswith("rtmlib.") for k in sys.modules)


def test_tool_runs_postprocess_without_a_session():
    rt = rtmlib_reference.load()
    t = rtmlib_reference.tool(rt.rtmpose.RTMPose, (192, 256))
    x = np.zeros((1, 2, 384), np.float32)
    y = np.zeros((1, 2, 512), np.float32)
    x[0, :, 10] = 1
    y[0, :, 20] = 1
    keypoints, scores = t.postprocess((x, y), np.array([[100.0, 100.0]]), np.array([[192.0, 256.0]]))
    assert keypoints.shape == (1, 2, 2) and scores.shape == (1, 2)
