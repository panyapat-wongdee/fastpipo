"""Comparison helpers of the fusion benchmarks (ported from bench_v0_4/5/6): bit-for-bit equality of result tuples, with
tied scores compared as sets of rows (the references order ties with an unstable sort)."""

from __future__ import annotations

import os

import numpy as np

LIMIT_S = 60.0  # a reference call slower than this is skipped for that size


def canonical(result):
    boxes, scores, labels = (np.asarray(x) for x in result)
    if len(scores) == 0:
        return boxes, scores, labels
    flat = boxes.reshape(len(boxes), -1)
    order = np.lexsort((labels,) + tuple(flat[:, k] for k in reversed(range(flat.shape[1]))) + (-scores,))
    return boxes[order], scores[order], labels[order]


def same(ref, got, shape=None):
    """Bit-identical tuples (values and dtypes), or identical as sets of rows when the scores tie."""
    if shape is not None:
        got = (np.asarray(got[0]).reshape(shape), got[1], got[2])

    def eq(a, b):
        return all(np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(x, y, equal_nan=True)
                   for x, y in zip(a, b))

    return len(ref) == len(got) and (eq(ref, got) or eq(canonical(ref), canonical(got)))


def must_equal(name, ref, got, shape=None):
    if not same(ref, got, shape):
        raise AssertionError(f"{name}: FastPiPo differs from the reference")
    return "equal"


def repeats_for(seconds, requested):
    """Fewer repeats for a slow reference: the protocol of the original scripts."""
    return requested if seconds < 1.0 else (max(3, requested // 2) if seconds < 10.0 else 3)


def available_gb():
    """Free memory in GB: /proc/meminfo on Linux, ``sysconf`` where it has the page counts, else unknown (``inf``, so a
    memory guard never skips a case on a host where the amount cannot be read)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (AttributeError, ValueError, OSError):
        return float("inf")


def break_ties(lists):
    """Copy of ``(boxes_list, scores_list, labels_list)`` with distinct float64 scores: ``1e-10 * index`` is added, far
    below the spacing of fp16 scores, so no distinct pair changes its order and ties get the input order."""
    scores, offset = [], 0
    for s in lists[1]:
        scores.append(np.asarray(s, dtype=np.float64) + (offset + np.arange(len(s))) * 1e-10)
        offset += len(s)
    return lists[0], scores, lists[2]


def agree(name, run_ref, run_got, lists):
    """``"equal"`` when FastPiPo equals the reference bit for bit on ``lists``; when real scores tie (the 3D detector's
    fp16 scores do) and the result differs, bit for bit on a copy with the ties broken (``ambiguous:<n tied>``): the
    references sort ties unstably, so a tied case can fuse differently, which is the documented difference."""

    def compare(data):
        ref, got = run_ref(data), run_got(data)
        if hasattr(got, "scores"):  # native result: values only, the reference may return float32 rows
            k = len(got.scores)
            ref = tuple(np.asarray(x, dtype=np.float64) for x in ref)
            ref = (ref[0].reshape(len(ref[1]), -1), ref[1], np.zeros(len(ref[1])))
            got = (got.boxes.reshape(k, -1), got.scores, np.zeros(k))
        return same(ref, got)

    if compare(lists):
        return "equal"
    scores = np.concatenate([np.asarray(s) for s in lists[1]])
    ties = int(len(scores) - len(np.unique(scores)))
    if ties and compare(break_ties(lists)):
        return f"ambiguous:{ties}"
    raise AssertionError(f"{name}: FastPiPo differs from the reference")
