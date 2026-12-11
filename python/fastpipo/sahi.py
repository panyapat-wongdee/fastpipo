"""SAHI-format entry points. Does not import the ``sahi`` package."""

from __future__ import annotations

from . import _types

import numpy as np
import numpy.typing as npt

import logging

from ._api import _METHODS, _check_options, _merge_impl
from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from . import _result

_log = logging.getLogger("fastpipo")


def _fast(method, arr, threshold, metric, class_agnostic, recheck_match=True):
    """One core call for float32/float64 ``(N, 6)`` input with N > 0 (any strides), else None.

    The core copies the columns and applies the input rules of the general path (``_merge_impl``) in the same
    order with the same messages; other dtypes and N = 0 take the general path.
    """
    if arr.dtype not in (np.float32, np.float64) or arr.shape[0] == 0:
        return None
    metric_code, threshold, _ = _check_options("sahi", metric, threshold, "auto", method, recheck_match, False)
    _log.debug("predictions: copying the (N, 6) columns to contiguous arrays")
    fn = _core.run_sahi_f32 if arr.dtype == np.float32 else _core.run_sahi_f64
    ob, os_, oc, keep, indptr, indices, merged = fn(
        _METHODS[method], arr, metric_code, threshold, class_agnostic, recheck_match
    )
    return _result.MergeResult(
        boxes=ob, scores=os_, class_ids=oc, keep=keep,
        groups=_result.Groups(indptr=indptr, indices=indices, merged=merged.view(np.bool_)),
    )

__all__ = [
    "FastGreedyNMMPostprocess",
    "FastNMMPostprocess",
    "FastNMSPostprocess",
    "greedy_nmm",
    "installed_nmm_recheck_match",
    "nmm",
    "nms",
    "register",
    "unregister",
]


def greedy_nmm(
    predictions: npt.ArrayLike,
    *,
    threshold: float = 0.5,
    metric: _types.Metric = "ios",
    class_agnostic: bool = False,
) -> _result.MergeResult:
    """Greedy NMM on SAHI's ``(N, 6)`` ``[x1, y1, x2, y2, score, class_id]`` array."""
    arr = np.asarray(predictions)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"predictions must have shape (N, 6), got {arr.shape}")
    fast = _fast("greedy_nmm", arr, threshold, metric, bool(class_agnostic))
    if fast is not None:
        return fast
    return _merge_impl(
        "greedy_nmm",
        arr[:, :4],
        arr[:, 4],
        arr[:, 5],
        threshold=threshold,
        metric=metric,
        class_agnostic=bool(class_agnostic),
        native=False,
    )


def nmm(
    predictions: npt.ArrayLike,
    *,
    threshold: float = 0.5,
    metric: _types.Metric = "ios",
    class_agnostic: bool = False,
    recheck_match: bool = False,
) -> _result.MergeResult:
    """Transitive NMM on SAHI's ``(N, 6)`` array (``recheck_match``: see :func:`fastpipo.nmm`; the default is SAHI 0.14.2)."""
    arr = np.asarray(predictions)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"predictions must have shape (N, 6), got {arr.shape}")
    fast = _fast("nmm", arr, threshold, metric, bool(class_agnostic), bool(recheck_match))
    if fast is not None:
        return fast
    return _merge_impl(
        "nmm",
        arr[:, :4],
        arr[:, 4],
        arr[:, 5],
        threshold=threshold,
        metric=metric,
        class_agnostic=bool(class_agnostic),
        recheck_match=bool(recheck_match),
        native=False,
    )


def installed_nmm_recheck_match() -> bool:
    """Whether the installed SAHI's ``NMMPostprocess`` re-checks members against the grown box.

    SAHI 0.14.1 always does (``True``). SAHI 0.14.2 (PR #1524) adds the class attribute ``_recheck_match``, ``False``
    for ``NMMPostprocess``; this returns the installed value.
    """
    from sahi.postprocess.combine import NMMPostprocess

    return bool(getattr(NMMPostprocess, "_recheck_match", True))


def nms(
    predictions: npt.ArrayLike,
    *,
    threshold: float = 0.5,
    metric: _types.Metric = "iou",
    class_agnostic: bool = False,
) -> np.ndarray:
    """NMS on SAHI's ``(N, 6)`` array. Returns kept input indices, in SAHI's output order."""
    arr = np.asarray(predictions)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"predictions must have shape (N, 6), got {arr.shape}")
    fast = _fast("nms", arr, threshold, metric, bool(class_agnostic))
    if fast is not None:
        return fast.keep
    return _merge_impl(
        "nms",
        arr[:, :4],
        arr[:, 4],
        arr[:, 5],
        threshold=threshold,
        metric=metric,
        class_agnostic=bool(class_agnostic),
        native=False,
    ).keep


class _FastPostprocess:
    """Shared body of the SAHI postprocess classes (boxes and masks).

    ``__call__`` passes lists shorter than two through, reads boxes, scores and class ids in one
    pass, calls FastPiPo once, and builds ``ObjectPrediction`` objects only for the output boxes.
    Predictions with masks are grouped by FastPiPo the same way (SAHI groups by box); each merge is
    then SAHI's own ``merge_object_prediction_pair``, so the masks are SAHI's polygon union. The
    ``sahi`` package is imported lazily, so importing ``fastpipo`` does not require it.
    """

    _method = "greedy_nmm"
    _sahi_class_name = "GreedyNMMPostprocess"

    def __init__(
        self, match_threshold: float = 0.5, match_metric: str = "IOU", class_agnostic: bool = True
    ) -> None:
        self.match_threshold = match_threshold
        self.match_metric = match_metric
        self.class_agnostic = class_agnostic

    def __call__(self, object_predictions):
        preds = list(object_predictions)
        if len(preds) < 2:
            return preds
        # SAHI's postprocess array is the float32 rounding of bbox.to_xyxy() (the stored, unshifted
        # box), score and category id; its phase 2 then uses the float64 originals.
        arr64 = np.array([(*p.bbox.box, p.score.value, p.category.id) for p in preds], dtype=np.float64)
        return self._merge(preds, arr64.astype(np.float32), arr64)

    def _merge(self, preds, arr, arr64):
        raise NotImplementedError


class _FastMergePostprocess(_FastPostprocess):
    """Postprocess classes that merge boxes (greedy NMM and NMM)."""

    def _run(self, arr, phase2):
        return _merge_impl(
            "greedy_nmm",
            arr[:, :4],
            arr[:, 4],
            arr[:, 5],
            threshold=self.match_threshold,
            metric=self.match_metric,
            class_agnostic=bool(self.class_agnostic),
            phase2=phase2,
            native=False,
        )

    def _merge(self, preds, arr, arr64):
        phase2 = (np.ascontiguousarray(arr64[:, :4]), np.ascontiguousarray(arr64[:, 4]))
        r = self._run(arr, phase2)
        merged_cum = np.concatenate(([0], np.cumsum(r.groups.merged, dtype=np.int64)))
        has_merge = (merged_cum[r.groups.indptr[1:]] - merged_cum[r.groups.indptr[:-1]]) > 1  # the keeper counts as merged
        keep = r.keep.tolist()
        if not has_merge.any():
            return [preds[k] for k in keep]
        if any(p.mask is not None for p in preds):
            return self._merge_with_masks(preds, r, keep)

        from sahi.prediction import ObjectPrediction

        name_of = {p.category.id: p.category.name for p in preds}
        boxes = r.boxes.tolist()
        scores = r.scores.tolist()
        classes = r.class_ids.tolist()
        out = []
        for t, k in enumerate(keep):
            if has_merge[t]:
                keeper = preds[k]
                out.append(
                    ObjectPrediction(
                        bbox=boxes[t],
                        category_id=classes[t],
                        category_name=name_of.get(classes[t]),
                        score=scores[t],
                        shift_amount=list(keeper.bbox.shift_amount),
                        full_shape=None,
                    )
                )
            else:
                out.append(preds[k])
        return out


    @staticmethod
    def _merge_with_masks(preds, r, keep):
        """SAHI's `_apply_merge` for the merges FastPiPo decided: the keeper absorbs, in SAHI's order, each
        member its phase 2 merged, through SAHI's own `merge_object_prediction_pair` (boxes, scores,
        categories and polygon masks), so the output equals SAHI's."""
        from sahi.postprocess.utils import merge_object_prediction_pair

        indptr, indices, merged = r.groups.indptr, r.groups.indices, r.groups.merged
        out = []
        for t, k in enumerate(keep):
            pred = preds[k]
            for pos in range(indptr[t] + 1, indptr[t + 1]):  # the first member is the keeper
                if merged[pos]:
                    pred = merge_object_prediction_pair(pred, preds[int(indices[pos])])
            out.append(pred)
        return out


class FastGreedyNMMPostprocess(_FastMergePostprocess):
    """Drop-in replacement for SAHI's ``GreedyNMMPostprocess`` (boxes and masks).

    Keepers that absorbed no member are returned as the original input objects; the others become
    new ``ObjectPrediction`` objects. With masks, FastPiPo finds the groups and SAHI's own
    ``merge_object_prediction_pair`` merges them (SAHI's polygon union), so the result equals SAHI's. Use
    :func:`register` to plug it into ``get_sliced_prediction``.
    """

    _method = "greedy_nmm"
    _sahi_class_name = "GreedyNMMPostprocess"


class FastNMMPostprocess(_FastMergePostprocess):
    """Drop-in replacement for SAHI's ``NMMPostprocess`` (transitive NMM).

    ``recheck_match=None`` (default) follows the installed SAHI (see
    :func:`installed_nmm_recheck_match`): SAHI 0.14.1 re-checks each member against the grown
    keeper box and drops it on no match; SAHI 0.14.2 (PR #1524) merges every member. ``True`` or ``False``
    forces one behavior. With masks, SAHI's own ``merge_object_prediction_pair`` merges the groups
    FastPiPo finds, as for :class:`FastGreedyNMMPostprocess`.
    """

    _method = "nmm"
    _sahi_class_name = "NMMPostprocess"
    _default_recheck_match = None

    def __init__(
        self,
        match_threshold: float = 0.5,
        match_metric: str = "IOU",
        class_agnostic: bool = True,
        recheck_match: bool | None = None,
    ) -> None:
        super().__init__(match_threshold, match_metric, class_agnostic)
        if recheck_match is None:
            recheck_match = self._default_recheck_match
        self.recheck_match = installed_nmm_recheck_match() if recheck_match is None else bool(recheck_match)

    def _run(self, arr, phase2):
        return _merge_impl(
            "nmm",
            arr[:, :4],
            arr[:, 4],
            arr[:, 5],
            threshold=self.match_threshold,
            metric=self.match_metric,
            class_agnostic=bool(self.class_agnostic),
            recheck_match=self.recheck_match,
            phase2=phase2,
            native=False,
        )


class FastNMSPostprocess(_FastPostprocess):
    """Drop-in replacement for SAHI's ``NMSPostprocess``.

    Returns the kept input objects in SAHI's output order (score descending); masks do not take part
    (SAHI's NMS decides on boxes).
    """

    _method = "nms"
    _sahi_class_name = "NMSPostprocess"

    def _merge(self, preds, arr, arr64):
        keep = nms(
            arr,
            threshold=self.match_threshold,
            metric=self.match_metric,
            class_agnostic=bool(self.class_agnostic),
        )
        return [preds[k] for k in keep.tolist()]


_REPLACEMENTS = {
    "GREEDYNMM": FastGreedyNMMPostprocess,
    "NMM": FastNMMPostprocess,
    "NMS": FastNMSPostprocess,
}
_saved_originals: dict | None = None


def register(nmm_recheck_match: bool | None = None) -> dict:
    """Make SAHI use the FastPiPo classes for ``GREEDYNMM``, ``NMM`` and ``NMS``.

    Replaces entries of ``sahi.predict.POSTPROCESS_NAME_TO_CLASS`` and returns the original
    classes. Calling it again returns the same originals. SAHI switches to ``NMS`` on its own for
    low model confidence, before this lookup, so that case uses :class:`FastNMSPostprocess` too.

    ``nmm_recheck_match`` sets the ``NMM`` behavior (see :class:`FastNMMPostprocess`): ``None``
    follows the installed SAHI, ``False`` gives SAHI PR #1524's transitive merge.
    """
    global _saved_originals
    import sahi.predict as predict

    table = predict.POSTPROCESS_NAME_TO_CLASS
    if _saved_originals is None:
        _saved_originals = {name: table[name] for name in _REPLACEMENTS}
    replacements = dict(_REPLACEMENTS)
    if nmm_recheck_match is not None:
        replacements["NMM"] = type(
            "FastNMMPostprocess",
            (FastNMMPostprocess,),
            {"_default_recheck_match": bool(nmm_recheck_match), "__module__": __name__},
        )
    table.update(replacements)
    return dict(_saved_originals)


def unregister(saved: dict | None = None) -> None:
    """Restore SAHI's own classes (the ones ``register`` returned, unless ``saved`` is given)."""
    global _saved_originals
    import sahi.predict as predict

    originals = saved if saved is not None else _saved_originals
    if originals is None:
        return
    predict.POSTPROCESS_NAME_TO_CLASS.update(originals)
    _saved_originals = None
