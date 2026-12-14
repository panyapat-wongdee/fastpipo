"""`import fastpipo` leaves the SAHI, supervision and ensemble-boxes adapters unimported until first access (v0.22,
PEP 562), and they stay reachable exactly as before."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

_ADAPTERS = ("ensemble_boxes", "sahi", "supervision")


def _run(code: str) -> dict:
    """Runs ``code`` in a fresh interpreter and returns the JSON its last line prints."""
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_import_leaves_adapters_and_metadata_unimported():
    result = _run("""
        import json, sys
        metadata_before = "importlib.metadata" in sys.modules
        import fastpipo
        print(json.dumps({
            "adapters": sorted(m for m in sys.modules if m in ("fastpipo.ensemble_boxes", "fastpipo.sahi",
                                                               "fastpipo.supervision", "fastpipo._sv_compat")),
            "references": sorted(m for m in ("sahi", "supervision", "ensemble_boxes", "cv2") if m in sys.modules),
            "metadata": "importlib.metadata" in sys.modules and not metadata_before,
            "in_dict": sorted(n for n in ("ensemble_boxes", "sahi", "supervision") if n in vars(fastpipo)),
        }))
    """)
    assert result == {"adapters": [], "references": [], "metadata": False, "in_dict": []}


@pytest.mark.parametrize("name", _ADAPTERS)
def test_adapter_reachable_as_attribute(name):
    result = _run(f"""
        import json, sys
        import fastpipo
        module = fastpipo.{name}
        print(json.dumps({{
            "name": module.__name__,
            "same": module is sys.modules["fastpipo.{name}"] and module is fastpipo.{name},
            "cached": vars(fastpipo).get("{name}") is module,
            "others": sorted(m for m in sys.modules if m.startswith("fastpipo.")
                             and m.split(".")[1] in {list(_ADAPTERS)!r} and m != "fastpipo.{name}"),
        }}))
    """)
    assert result == {"name": f"fastpipo.{name}", "same": True, "cached": True, "others": []}


@pytest.mark.parametrize("name", _ADAPTERS)
def test_adapter_reachable_by_from_import(name):
    result = _run(f"""
        import json, sys
        from fastpipo import {name} as by_from
        import fastpipo.{name} as by_import
        import fastpipo
        print(json.dumps({{"same": by_from is by_import is fastpipo.{name} is sys.modules["fastpipo.{name}"]}}))
    """)
    assert result == {"same": True}


def test_dir_and_all_list_the_adapters():
    result = _run("""
        import json
        import fastpipo
        print(json.dumps({"dir": [n for n in ("ensemble_boxes", "sahi", "supervision") if n in dir(fastpipo)],
                          "all": [n for n in ("ensemble_boxes", "sahi", "supervision") if n in fastpipo.__all__]}))
    """)
    assert result == {"dir": list(_ADAPTERS), "all": list(_ADAPTERS)}


def test_star_import_and_register_keep_working():
    pytest.importorskip("sahi")
    result = _run("""
        import json
        from fastpipo import *
        import fastpipo
        import sahi.predict
        originals = fastpipo.sahi.register()
        swapped = sahi.predict.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] is fastpipo.sahi.FastGreedyNMMPostprocess
        fastpipo.sahi.unregister()
        restored = sahi.predict.POSTPROCESS_NAME_TO_CLASS["GREEDYNMM"] is originals["GREEDYNMM"]
        print(json.dumps({"star": [n in globals() for n in ("ensemble_boxes", "sahi", "supervision")],
                          "register": [swapped, restored]}))
    """)
    assert result == {"star": [True, True, True], "register": [True, True]}


def test_unknown_attribute_raises_attribute_error():
    import fastpipo

    with pytest.raises(AttributeError, match="no attribute 'not_a_module'"):
        fastpipo.not_a_module  # noqa: B018
