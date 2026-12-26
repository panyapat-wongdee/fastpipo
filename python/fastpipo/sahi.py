"""SAHI-format entry points. Does not import the ``sahi`` package."""

from __future__ import annotations

import functools

from . import _types

import numpy as np
import numpy.typing as npt

import logging

from ._api import _METHODS, _SEMANTICS, _SAHI_SEMANTICS, _check_options, _merge_impl
from ._checks import check_option as _check_option
from . import _core  # type: ignore[attr-defined]  # _core.pyi is generated at build time
from . import _result

_log = logging.getLogger("fastpipo")


def _fast(method, arr, threshold, metric, class_agnostic, semantics="sahi"):
    """One core call for float32/float64 ``(N, 6)`` input with N > 0 (any strides), else None.

    The core copies the columns and applies the input rules of the general path (``_merge_impl``) in the same
    order with the same messages; other dtypes and N = 0 take the general path.
    """
    if arr.dtype not in (np.float32, np.float64) or arr.shape[0] == 0:
        return None
    metric_code, threshold, _ = _check_options(semantics, metric, threshold, "auto", method, False)
    _log.debug("predictions: copying the (N, 6) columns to contiguous arrays")
    fn = _core.run_sahi_f32 if arr.dtype == np.float32 else _core.run_sahi_f64
    ob, os_, oc, keep, indptr, indices, merged = fn(
        _METHODS[method], _SEMANTICS[semantics], arr, metric_code, threshold, class_agnostic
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
    "installed_semantics",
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
    semantics: _types.SahiSemantics = "sahi",
) -> _result.MergeResult:
    """Greedy NMM on SAHI's ``(N, 6)`` ``[x1, y1, x2, y2, score, class_id]`` array (``semantics``: see
    :func:`fastpipo.greedy_nmm`; the default is the rule of SAHI 0.16.0)."""
    _check_option(semantics, "semantics", _SAHI_SEMANTICS)
    arr = np.asarray(predictions)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"predictions must have shape (N, 6), got {arr.shape}")
    fast = _fast("greedy_nmm", arr, threshold, metric, bool(class_agnostic), semantics)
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
        semantics=semantics,
        native=False,
    )


def nmm(
    predictions: npt.ArrayLike,
    *,
    threshold: float = 0.5,
    metric: _types.Metric = "ios",
    class_agnostic: bool = False,
    semantics: _types.SahiSemantics = "sahi",
) -> _result.MergeResult:
    """Transitive NMM on SAHI's ``(N, 6)`` array (``semantics``: see :func:`fastpipo.nmm`; the default is the rule of
    SAHI 0.16.0)."""
    _check_option(semantics, "semantics", _SAHI_SEMANTICS)
    arr = np.asarray(predictions)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(f"predictions must have shape (N, 6), got {arr.shape}")
    fast = _fast("nmm", arr, threshold, metric, bool(class_agnostic), semantics)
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
        semantics=semantics,
        native=False,
    )


def installed_semantics() -> str:
    """The ``semantics`` whose merge rule the installed SAHI follows.

    ``"sahi"`` for 0.16.0 and later, ``"sahi_0_15"`` for 0.14.2 to 0.15.0 and ``"sahi_0_14_1"`` before. It is read
    from SAHI's code, not from its version: 0.14.2 to 0.15.0 have the class attribute ``NMMPostprocess._recheck_match``,
    and the merge loop of 0.14.1 and older calls ``has_match`` without it. 0.16.0 has neither.
    """
    import sahi.postprocess.combine as combine

    recheck = getattr(combine.NMMPostprocess, "_recheck_match", None)
    if recheck is None:
        return "sahi_0_14_1" if hasattr(combine, "has_match") else "sahi"
    return "sahi_0_14_1" if recheck else "sahi_0_15"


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


def _construct_prediction(box, category_id, category_name, score, shift_amount):
    from sahi.prediction import ObjectPrediction

    return ObjectPrediction(bbox=box, category_id=category_id, category_name=category_name, score=score,
                            shift_amount=list(shift_amount), full_shape=None)


def _fast_prediction_factory():
    """An ``ObjectPrediction`` built field by field, as ``ObjectPrediction(bbox, category_id, category_name, score,
    shift_amount, full_shape=None)`` sets them for a merged box (no mask; non-negative boxes, as merged boxes of valid
    predictions are): the score wrapper, ``mask=None``, the bounding box after the constructor's clamp, the category
    (its name, or ``str(id)`` when empty) and ``merged=None``. About half the cost of the constructor."""
    from sahi.annotation import BoundingBox, Category
    from sahi.prediction import ObjectPrediction, PredictionScore

    new = object.__new__
    categories: dict = {}

    def make(box, category_id, category_name, score, shift_amount):
        sc = new(PredictionScore)
        sc.value = score
        # max(v, 0) as the constructor computes it (it returns v unless 0 > v, so -0.0 and NaN stay)
        xmin = 0 if 0 > box[0] else box[0]
        ymin = 0 if 0 > box[1] else box[1]
        bb = new(BoundingBox)  # frozen dataclasses keep their fields in __dict__
        d = bb.__dict__
        d["box"] = [xmin, ymin, max(box[2], xmin), max(box[3], ymin)]
        d["shift_amount"] = (int(shift_amount[0]), int(shift_amount[1]))
        cat = categories.get(category_id)
        if cat is None or cat.name != (category_name if category_name else str(category_id)):
            cat = new(Category)
            d = cat.__dict__
            d["id"] = category_id
            d["name"] = category_name if category_name else str(category_id)
            categories[category_id] = cat  # frozen: every merged row of the process can share it
        obj = new(ObjectPrediction)
        obj.__dict__ = {"score": sc, "mask": None, "bbox": bb, "category": cat, "merged": None}
        return obj

    return make


def _same_prediction(a, b) -> bool:
    """Field-by-field equality of two predictions (type, attribute names and order, and every value)."""
    if type(a) is not type(b) or list(vars(a)) != list(vars(b)):
        return False
    for name in vars(a):
        x, y = getattr(a, name), getattr(b, name)
        if hasattr(x, "__dict__") or hasattr(y, "__dict__"):
            if type(x) is not type(y) or vars(x) != vars(y) or list(vars(x)) != list(vars(y)):
                return False
            for u, v in zip(vars(x).values(), vars(y).values()):
                if type(u) is not type(v) or (isinstance(u, (list, tuple)) and [type(e) for e in u] != [type(e) for e in v]):
                    return False
        elif x != y or type(x) is not type(y):
            return False
    return True


@functools.lru_cache(maxsize=None)
def _prediction_factory():
    """The fast factory when it builds what the installed SAHI's constructor builds (checked once on sample values),
    else the constructor."""
    samples = [([1.5, 2.25, 30.0, 40.5], 3, "car", 0.75, (16, 32)), ([0.0, 0.0, 1.0, 1.0], 0, "", 0.5, (0, 0)),
               ([5.0, 6.0, 5.0, 6.0], 7, None, 0.1, (1, 2)), ([-0.0, 0.0, 2.0, 3.0], 1, "a", 0.2, [3.0, 4.0])]
    try:
        fast = _fast_prediction_factory()
        if all(_same_prediction(fast(*v), _construct_prediction(*v)) for v in samples):
            return fast
    except Exception:  # noqa: BLE001  # a SAHI whose classes cannot be built field by field: use its constructor
        pass
    return _construct_prediction


def _match_metric(value) -> str:
    """``"IOU"`` or ``"IOS"`` in any case and with surrounding spaces, as SAHI 0.18.0 reads it. SAHI 0.16.0 and older
    compute IoS for every string but ``"IOU"``, which hides a typing error, so this raises on every SAHI."""
    metric = str(value).strip().upper()
    if metric not in ("IOU", "IOS"):
        raise ValueError(f"unknown match_metric {value!r}; expected 'IOU' or 'IOS'")
    return metric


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
        self.match_metric = _match_metric(match_metric)
        self.class_agnostic = class_agnostic

    def __call__(self, object_predictions):
        preds = list(object_predictions)
        if len(preds) < 2:
            return preds
        # SAHI's postprocess array is the float32 rounding of bbox.to_xyxy() (the stored, unshifted
        # box), score and category id; its phase 2 then uses the float64 originals.
        flat: list = []  # one flat list converts faster than a list of rows (same float64 values)
        extend, append = flat.extend, flat.append
        for p in preds:
            extend(p.bbox.box)
            append(p.score.value)
            append(p.category.id)
        arr64 = np.array(flat, dtype=np.float64).reshape(-1, 6)
        return self._merge(preds, arr64.astype(np.float32), arr64)

    def _merge(self, preds, arr, arr64):
        raise NotImplementedError


class _FastMergePostprocess(_FastPostprocess):
    """Postprocess classes that merge boxes (greedy NMM and NMM)."""

    _default_semantics: str | None = None

    def __init__(
        self,
        match_threshold: float = 0.5,
        match_metric: str = "IOU",
        class_agnostic: bool = True,
        semantics: _types.SahiSemantics | None = None,
    ) -> None:
        super().__init__(match_threshold, match_metric, class_agnostic)
        rule = semantics if semantics is not None else self._default_semantics
        self.semantics = installed_semantics() if rule is None else _check_option(rule, "semantics", _SAHI_SEMANTICS)

    def _run(self, arr, phase2):
        return _merge_impl(
            self._method,
            arr[:, :4],
            arr[:, 4],
            arr[:, 5],
            threshold=self.match_threshold,
            metric=self.match_metric,
            class_agnostic=bool(self.class_agnostic),
            semantics=self.semantics,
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
        for p in preds:  # a plain loop: any() over a generator costs twice as much
            if p.mask is not None:
                return self._merge_with_masks(preds, r, keep)

        boxes = r.boxes.tolist()
        scores = r.scores.tolist()
        make = _prediction_factory()
        category_rows = self._category_rows(r, arr64[:, 4], keep)
        out = [preds[k] for k in keep]
        for t in np.flatnonzero(has_merge).tolist():
            keeper = out[t]
            category = preds[category_rows[t]].category
            out[t] = make(boxes[t], category.id, category.name, scores[t], keeper.bbox.shift_amount)
        return out

    @staticmethod
    def _category_rows(r, raw, keep) -> list:
        """The input row whose category each output row takes, by SAHI's `get_merged_category`: a merged member
        replaces the category so far unless the score so far (``raw``, float64) is strictly higher. So it is the last
        merged member at the group's highest score: the keeper, unless a member ties with it in float32."""
        indptr, indices = r.groups.indptr, r.groups.indices
        sizes = np.diff(indptr)
        scores = np.where(r.groups.merged, raw[indices], -np.inf)
        if np.count_nonzero(scores >= np.repeat(raw[r.keep], sizes)) == len(keep):
            return keep  # only the keepers themselves
        top = np.flatnonzero(scores == np.repeat(np.maximum.reduceat(scores, indptr[:-1]), sizes))
        return indices[top[np.searchsorted(top, indptr[1:]) - 1]].tolist()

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

    ``semantics=None`` (default) follows the installed SAHI (see :func:`installed_semantics`): SAHI 0.16.0 merges every
    box that matches the keeper, older releases check each one again against the box grown so far and drop it on no
    match. ``"sahi"``, ``"sahi_0_15"`` or ``"sahi_0_14_1"`` forces one rule (see :func:`fastpipo.greedy_nmm`).

    Keepers that absorbed no member are returned as the original input objects; the others become
    new ``ObjectPrediction`` objects. With masks, FastPiPo finds the groups and SAHI's own
    ``merge_object_prediction_pair`` merges them (SAHI's polygon union), so the result equals SAHI's. Use
    :func:`register` to plug it into ``get_sliced_prediction``.
    """

    _method = "greedy_nmm"
    _sahi_class_name = "GreedyNMMPostprocess"


class FastNMMPostprocess(_FastMergePostprocess):
    """Drop-in replacement for SAHI's ``NMMPostprocess`` (transitive NMM).

    ``semantics`` is as for :class:`FastGreedyNMMPostprocess`; the three rules are described in :func:`fastpipo.nmm`.
    With masks, SAHI's own ``merge_object_prediction_pair`` merges the groups FastPiPo finds.
    """

    _method = "nmm"
    _sahi_class_name = "NMMPostprocess"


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


def register(semantics: _types.SahiSemantics | None = None) -> dict:
    """Make SAHI use the FastPiPo classes for ``GREEDYNMM``, ``NMM`` and ``NMS``.

    Replaces entries of ``sahi.predict.POSTPROCESS_NAME_TO_CLASS`` and returns the original
    classes. Calling it again returns the same originals. SAHI switches to ``NMS`` on its own for
    low model confidence, before this lookup, so that case uses :class:`FastNMSPostprocess` too.

    ``semantics`` is the rule of ``GREEDYNMM`` and ``NMM`` (see :class:`FastGreedyNMMPostprocess`): ``None`` follows
    the installed SAHI.
    """
    global _saved_originals
    import sahi.predict as predict

    table = predict.POSTPROCESS_NAME_TO_CLASS
    if _saved_originals is None:
        _saved_originals = {name: table[name] for name in _REPLACEMENTS}
    replacements = dict(_REPLACEMENTS)
    if semantics is not None:
        rule = _check_option(semantics, "semantics", _SAHI_SEMANTICS)
        for name in ("GREEDYNMM", "NMM"):
            base = _REPLACEMENTS[name]
            replacements[name] = type(
                base.__name__, (base,), {"_default_semantics": rule, "__module__": __name__, "__doc__": base.__doc__}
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
