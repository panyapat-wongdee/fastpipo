"""Reference behavior the bit-for-bit implementations depend on, probed against the installed libraries.

Each probe checks one assumption (NumPy's ``exp`` and pairwise sums, NEP 50 scalar rules, numba's integer typing in
ensemble-boxes, supervision's polygon operand order, ...) and returns ``{"pass": bool, "detail": {...}}``. They ran as
scripts in CI before v0.17 (``v0_4_step0.py`` and its siblings); they are tests now. The probes of the three modules that
CI did not run (``nms_typing``, ``soft_nms_dtypes``, ``ensemble_arithmetic``, ``supervision_fusion``, ``timing``) are
still there and run by hand: ``python tests/python/reference/probes_v0_4.py --probe nms_typing``.
"""

import json

import pytest

PROBES = {
    "probes_v0_4": ("exp", "sum_order", "nep50"),
    "probes_v0_5": ("vectorize", "sum8", "axis0", "floor_mod", "sv_operands"),
    "probes_v0_6": ("numba_types", "numba_nan", "iou_1d", "rescale_3d", "dtype_3d", "division_warnings"),
}


@pytest.mark.parametrize(
    "module,name", [(m, n) for m, names in PROBES.items() for n in names], ids=lambda v: v
)
def test_reference_probe(module, name):
    import importlib

    probes = importlib.import_module(f"reference.{module}")
    try:
        result = probes.PROBES[name]()
    except ImportError as exc:  # a reference library that is not installed: a skip CI turns into a failure
        pytest.skip(f"could not import '{exc.name}': the probe {name} needs it")
    assert result["pass"], f"{module}.{name} failed: {json.dumps(result['detail'], sort_keys=True)[:2000]}"
