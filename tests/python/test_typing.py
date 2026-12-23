"""The public API is typed: `__all__` is exact, annotations resolve, and the wheel ships `py.typed` and the stub."""

import inspect
import pathlib
import runpy
import types
import typing

import pytest

import fastpipo
import fastpipo.ensemble_boxes
import fastpipo.sahi
import fastpipo.supervision

MODULES = [fastpipo, fastpipo.sahi, fastpipo.supervision, fastpipo.ensemble_boxes]


def _reference_namespace() -> dict:
    """Names the string annotations of the adapters use: supervision and SAHI types."""
    ns = {}
    sv = pytest.importorskip("supervision")
    ns["sv"] = sv
    sahi_prediction = pytest.importorskip("sahi.prediction")
    ns["ObjectPrediction"] = sahi_prediction.ObjectPrediction
    return ns


def _public_names(mod):
    for name in mod.__all__:
        yield mod, name, getattr(mod, name)


def _public_callables():
    out = []
    for mod in MODULES:
        for _, name, obj in _public_names(mod):
            if inspect.isfunction(obj) or inspect.isclass(obj):
                out.append(pytest.param(mod, name, id=f"{mod.__name__}.{name}"))
    return out


@pytest.mark.parametrize("mod", MODULES, ids=lambda m: m.__name__)
def test_all_is_exact(mod):
    public = {n for n in vars(mod) if not n.startswith("_")}
    exported = set(mod.__all__) - {"__version__"}
    hidden = {n for n in public if isinstance(getattr(mod, n), types.ModuleType) and n not in exported}
    hidden.add("annotations")
    assert exported <= public
    assert public - hidden == exported


def _functions_of(obj):
    if inspect.isfunction(obj):
        yield obj.__qualname__, obj
    elif inspect.isclass(obj):
        for name, member in vars(obj).items():
            if name.startswith("__") and name not in ("__init__", "__call__"):
                continue
            if isinstance(member, (staticmethod, classmethod)):
                member = member.__func__
            if inspect.isfunction(member) and (not name.startswith("_") or name in ("__init__", "__call__")):
                yield f"{obj.__qualname__}.{name}", member


@pytest.mark.parametrize("mod,name", _public_callables())
def test_hints_resolve_and_cover_every_parameter(mod, name):
    obj = getattr(mod, name)
    ns = _reference_namespace()
    for qualname, fn in _functions_of(obj):
        hints = typing.get_type_hints(fn, localns=ns)
        params = [p for p in inspect.signature(fn).parameters if p not in ("self", "cls")]
        missing = [p for p in params if p not in hints]
        assert not missing, f"{mod.__name__}.{qualname}: unannotated {missing}"
        if not (qualname.endswith(".__init__")):
            assert "return" in hints, f"{mod.__name__}.{qualname}: no return annotation"


def test_py_typed_and_stub_installed():
    from fastpipo import _core

    assert (pathlib.Path(fastpipo.__file__).parent / "py.typed").exists()
    assert (pathlib.Path(_core.__file__).parent / "_core.pyi").exists()  # next to the compiled module


def test_package_passes_mypy():
    """The package type-checks (the extension is typed as Any in the source tree: its stub is built with the wheel)."""
    try:
        from mypy import api
    except ImportError:  # a development tool, not a reference library: no FASTPIPO_REQUIRE_REFERENCES
        pytest.skip("mypy is not installed")
    root = pathlib.Path(fastpipo.__file__).resolve().parents[2]
    if not (root / "pyproject.toml").exists():
        pytest.skip("not a source tree (installed wheel)")
    out, err, status = api.run(["--config-file", str(root / "pyproject.toml"), str(root / "python" / "fastpipo")])
    assert status == 0, out + err


def test_documented_calls_run():
    """`python -m mypy` checks the same file (`files` in pyproject.toml), so the annotations accept these calls."""
    runpy.run_path(str(pathlib.Path(__file__).with_name("typed_user_code.py")))
