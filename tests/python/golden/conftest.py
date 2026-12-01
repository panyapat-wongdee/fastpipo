import pytest


@pytest.fixture(params=["numpy", "numba"])
def backend(request):
    """Select SAHI's postprocess backend explicitly, then restore 'auto'."""
    pytest.importorskip("sahi")
    if request.param == "numba":
        pytest.importorskip("numba")
    from sahi.postprocess.backends import set_postprocess_backend

    set_postprocess_backend(request.param)
    yield request.param
    set_postprocess_backend("auto")
