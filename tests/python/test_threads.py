"""fpp.set_num_threads / fpp.get_num_threads: the default, the environment, the torch rule, concurrent calls, fork
and exit (v0.21)."""

from __future__ import annotations

import json
import multiprocessing
import os
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import fastpipo as fpp
from fastpipo import _core

_ENV_KEYS = ("FASTPIPO_NUM_THREADS", "OMP_NUM_THREADS")


def _run(code: str, timeout: float = 60.0, **env: str) -> subprocess.CompletedProcess[str]:
    """Runs ``code`` in a fresh interpreter with only the given thread variables set."""
    full = {k: v for k, v in os.environ.items() if k not in _ENV_KEYS}
    full.update(env)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=full, capture_output=True, text=True,
                          timeout=timeout)


def _threads_in_subprocess(prelude: str = "", **env: str) -> dict:
    code = prelude + textwrap.dedent("""
        import json
        import fastpipo as fpp
        from fastpipo import _core
        print(json.dumps({"threads": fpp.get_num_threads(), "cores": _core.available_physical_cores()}))
    """)
    done = _run(code, **env)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def _default_cap(cores: int) -> int:
    return max(1, min(cores, 8))


@pytest.fixture
def restore_threads():
    yield
    _core.reset_num_threads()


def _boxes(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 2000, size=(n, 2))
    wh = rng.uniform(5, 60, size=(n, 2))
    boxes = np.concatenate([xy, xy + wh], axis=1).astype(np.float32)
    return boxes, rng.uniform(0.05, 1.0, size=n).astype(np.float32)


# ---- default and environment ----


def test_default_is_physical_cores_capped_at_8():
    got = _threads_in_subprocess()
    assert got["cores"] >= 1
    assert got["threads"] == _default_cap(got["cores"])


@pytest.mark.parametrize(("value", "expected"), [("3", 3), ("12", 12), (" 5 ", 5)])
def test_fastpipo_num_threads_sets_the_count_and_may_exceed_the_cap(value, expected):
    assert _threads_in_subprocess(FASTPIPO_NUM_THREADS=value)["threads"] == expected


@pytest.mark.parametrize("value", ["0", "-2", "abc", "2,1", "1.5"])
def test_an_invalid_fastpipo_num_threads_raises_at_import(value):
    done = _run("""
        try:
            import fastpipo
        except ValueError as err:
            print("ValueError:", err)
        else:
            print("no error")
    """, FASTPIPO_NUM_THREADS=value)
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("ValueError:"), done.stdout
    assert "FASTPIPO_NUM_THREADS" in done.stdout
    assert repr(value) in done.stdout


@pytest.mark.parametrize("call", ["greedy_nmm", "nms", "box_iou", "soft_nms", "decode_yolo"])
def test_an_invalid_fastpipo_num_threads_fails_before_any_call(call):
    """Small inputs never reach a parallel section, so the variable is checked at import, not per call."""
    done = _run(f"""
        try:
            import numpy as np
            import fastpipo as fpp
            boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
            scores = np.array([0.9, 0.8, 0.7], np.float32)
            call = "{call}"
            if call == "box_iou":
                fpp.box_iou(boxes, boxes)
            elif call == "decode_yolo":
                fpp.decode_yolo(np.ones((1, 6, 4), np.float32))
            else:
                getattr(fpp, call)(boxes, scores)
        except ValueError as err:
            print("ValueError:", err)
        else:
            print("no error")
    """, FASTPIPO_NUM_THREADS="eight")
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("ValueError:") and "FASTPIPO_NUM_THREADS" in done.stdout, done.stdout


def test_omp_num_threads_lowers_the_default():
    got = _threads_in_subprocess(OMP_NUM_THREADS="2")
    assert got["threads"] == min(2, _default_cap(got["cores"]))


def test_omp_num_threads_never_raises_the_default():
    got = _threads_in_subprocess(OMP_NUM_THREADS="64")
    assert got["threads"] == _default_cap(got["cores"])


def test_omp_num_threads_reads_the_first_element_of_a_list():
    got = _threads_in_subprocess(OMP_NUM_THREADS="4,2")
    assert got["threads"] == min(4, _default_cap(got["cores"]))


@pytest.mark.parametrize("value", ["x", "0", "", "-1"])
def test_an_invalid_omp_num_threads_is_ignored(value):
    got = _threads_in_subprocess(OMP_NUM_THREADS=value)
    assert got["threads"] == _default_cap(got["cores"])


def test_fastpipo_num_threads_wins_over_omp_num_threads():
    assert _threads_in_subprocess(FASTPIPO_NUM_THREADS="6", OMP_NUM_THREADS="2")["threads"] == 6


# ---- the torch rule ----

_FAKE_TORCH = """
import sys, types
sys.modules["torch"] = types.SimpleNamespace(get_num_threads=lambda: 1)
"""


def test_loaded_torch_bounds_the_default():
    assert _threads_in_subprocess(_FAKE_TORCH)["threads"] == 1


def test_an_explicit_setting_skips_the_torch_rule():
    assert _threads_in_subprocess(_FAKE_TORCH, FASTPIPO_NUM_THREADS="4")["threads"] == 4
    done = _run(_FAKE_TORCH + "import fastpipo as fpp\nfpp.set_num_threads(4)\nprint(fpp.get_num_threads())\n")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "4"


def test_fastpipo_never_imports_torch():
    done = _run("""
        import sys
        import numpy as np
        import fastpipo as fpp
        fpp.get_num_threads()
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)
        fpp.greedy_nmm(boxes, np.array([0.9, 0.8], dtype=np.float32))
        print("torch" in sys.modules)
    """)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "False"


# ---- set_num_threads ----


@pytest.mark.parametrize("value", [True, np.bool_(True), 2.0, "2", None])
def test_set_num_threads_rejects_a_non_integer(value, restore_threads):
    with pytest.raises(TypeError, match="n must be an integer"):
        fpp.set_num_threads(value)


@pytest.mark.parametrize("value", [0, -1])
def test_set_num_threads_rejects_a_count_below_one(value, restore_threads):
    with pytest.raises(ValueError, match="n must be an integer >= 1"):
        fpp.set_num_threads(value)


def test_set_num_threads_rejects_a_count_above_1024(restore_threads):
    fpp.set_num_threads(1024)
    with pytest.raises(ValueError, match="n must be an integer <= 1024"):
        fpp.set_num_threads(1025)
    assert fpp.get_num_threads() == 1024


def test_fastpipo_num_threads_above_1024_raises_at_import():
    done = _run("import fastpipo", FASTPIPO_NUM_THREADS="100000")
    assert done.returncode != 0
    assert "FASTPIPO_NUM_THREADS must be an integer between 1 and 1024" in done.stderr


def test_set_num_threads_changes_get_num_threads(restore_threads):
    fpp.set_num_threads(3)
    assert fpp.get_num_threads() == 3
    fpp.set_num_threads(np.int64(64))
    assert fpp.get_num_threads() == 64


# ---- concurrency, fork and exit ----


def _merge_arrays(seed: int = 0) -> list[np.ndarray]:
    boxes, scores = _boxes(5000, seed)
    result = fpp.greedy_nmm(boxes, scores, threshold=0.3)
    return [result.keep, result.boxes, result.scores, result.groups.indptr, result.groups.indices]


def test_calls_from_sixteen_python_threads_return_the_bits_of_one_call(restore_threads):
    fpp.set_num_threads(4)
    expected = _merge_arrays()
    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(lambda _: _merge_arrays(), range(64)))
    for got in results:
        for a, b in zip(got, expected):
            assert a.dtype == b.dtype and np.array_equal(a, b)


def _child(queue) -> None:
    queue.put([a.tobytes() for a in _merge_arrays()])


@pytest.mark.skipif(sys.platform == "win32" or "fork" not in multiprocessing.get_all_start_methods(),
                    reason="the fork start method is POSIX only")
def test_a_forked_child_returns_the_same_bits(restore_threads):
    fpp.set_num_threads(4)
    expected = [a.tobytes() for a in _merge_arrays()]
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    child = ctx.Process(target=_child, args=(queue,))
    child.start()
    got = queue.get(timeout=30)
    child.join(timeout=30)
    assert child.exitcode == 0
    assert got == expected


def test_the_interpreter_exits_after_a_multithreaded_call():
    done = _run("""
        import numpy as np
        import fastpipo as fpp
        fpp.set_num_threads(8)
        rng = np.random.default_rng(0)
        xy = rng.uniform(0, 2000, size=(20000, 2))
        boxes = np.concatenate([xy, xy + 20], axis=1).astype(np.float32)
        fpp.greedy_nmm(boxes, rng.uniform(size=20000).astype(np.float32))
        print("ok")
    """, timeout=30)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


@pytest.mark.skipif(sys.platform == "win32" or "fork" not in multiprocessing.get_all_start_methods(),
                    reason="the dataset is defined in a -c script, which only the fork start method can run")
def test_dataloader_workers_get_one_thread():
    pytest.importorskip("torch")
    done = _run("""
        import torch
        from torch.utils.data import DataLoader, Dataset
        import fastpipo as fpp

        class Threads(Dataset):
            def __len__(self):
                return 4

            def __getitem__(self, i):
                return fpp.get_num_threads()

        if __name__ == "__main__":
            fpp.get_num_threads()  # resolved in the parent first
            print(sorted(int(x) for x in DataLoader(Threads(), num_workers=2, batch_size=None,
                                                       multiprocessing_context="fork")))
    """, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "[1, 1, 1, 1]"
