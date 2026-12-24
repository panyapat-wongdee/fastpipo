"""The benchmark harness (benchmarks/harness): timing protocol and environment record."""

import builtins
import os

import numpy as np
import pytest

from benchmarks.harness import report, timing


def test_env_info_portable(monkeypatch):
    """Windows has no os.getloadavg and no /proc/cpuinfo; the record must not raise."""

    def no_loadavg():
        raise OSError("no load average")

    monkeypatch.setattr(os, "getloadavg", no_loadavg, raising=False)
    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path) == "/proc/cpuinfo":
            raise OSError("no cpuinfo")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    info = report.env_info()
    assert info["loadavg"] is None
    assert info["cpu"] is None or isinstance(info["cpu"], str)
    assert "os" in info and "fastpipo_version" in info


def test_env_info_names_the_hardware_class_not_the_host(monkeypatch):
    """What a published run says about the machine: CPU, GPU, memory and the label its operator gives it. The kernel
    build and the host name identify a private machine and explain no timing."""
    import platform

    monkeypatch.setattr(platform, "platform", lambda *a, **k: "Linux-9.9.9-private-build-x86_64")
    monkeypatch.setattr(platform, "node", lambda: "private-host")
    monkeypatch.setenv("FASTPIPO_BENCH_MACHINE", "Google Colab, L4 runtime")
    info = report.env_info()
    assert info["platform"] == f"{platform.system()} {platform.machine()}"
    assert info["machine"] == "Google Colab, L4 runtime"
    assert info["memory_gib"] is None or info["memory_gib"] > 0
    assert "private" not in str(info)
    monkeypatch.delenv("FASTPIPO_BENCH_MACHINE")
    assert report.env_info()["machine"] is None


def test_env_info_without_getloadavg_attribute(monkeypatch):
    monkeypatch.delattr(os, "getloadavg", raising=False)
    assert report.env_info()["loadavg"] is None


def test_interleaved_rotation():
    calls = []
    variants = {n: (lambda n=n: calls.append(n)) for n in "ABC"}
    samples = timing.interleaved(variants, warmup=2, repeats=3)
    assert calls[:6] == ["A", "B", "C", "A", "B", "C"]  # the warm-ups keep the declared order
    assert calls[6:] == ["A", "B", "C", "B", "C", "A", "C", "A", "B"]
    assert {k: len(v) for k, v in samples.items()} == {"A": 3, "B": 3, "C": 3}


def test_summarize_noisy():
    quiet = timing.summarize([1.0, 1.0, 1.0, 1.1])
    noisy = timing.summarize([1.0, 1.0, 1.0, 10.0])
    assert quiet["noisy"] is False
    assert noisy["noisy"] is True
    assert noisy["median_ms"] == 1.0 and noisy["n"] == 4


def test_write_and_read_json(tmp_path):
    path = report.write_json({"a": np.float32(1.5), "b": [1, 2]}, tmp_path / "sub" / "r.json")
    assert report.read_json(path) == {"a": 1.5, "b": [1, 2]}


def test_guarded_warmup_reports_slow_call():
    ok, seconds, reason = timing.guarded_warmup(lambda: None, limit_s=60.0)
    assert ok and reason == "" and seconds >= 0.0
    ok, _, reason = timing.guarded_warmup(lambda: None, limit_s=-1.0)
    assert not ok and "warm-up" in reason


def test_rtmlib_reference_unavailable_names_the_fetch_command(monkeypatch, tmp_path):
    from benchmarks.harness import rtmlib_reference

    monkeypatch.delenv("FASTPIPO_RTMLIB_WHEEL", raising=False)
    monkeypatch.setenv("FASTPIPO_BENCH_DATA", str(tmp_path))
    monkeypatch.setattr(rtmlib_reference, "_cached", None)
    monkeypatch.setitem(__import__("sys").modules, "cv2", None)  # an environment without OpenCV (the cibuildwheel one)
    with pytest.raises(rtmlib_reference.ReferenceUnavailable, match="fetch rtmlib-wheel"):
        rtmlib_reference.load()
    assert issubclass(rtmlib_reference.ReferenceUnavailable, ImportError)


def test_rtmlib_reference_reads_the_wheel_from_the_cache(monkeypatch, tmp_path):
    import os
    import shutil
    from pathlib import Path

    from benchmarks.harness import rtmlib_reference

    source = os.environ.get("FASTPIPO_RTMLIB_WHEEL", "")
    if not source or not Path(source).is_file():
        pytest.skip("could not import 'rtmlib': set FASTPIPO_RTMLIB_WHEEL to the rtmlib 0.0.16 wheel")
    cached = tmp_path / "rtmlib-wheel"
    cached.mkdir()
    shutil.copy(source, cached / "rtmlib-0.0.16-py3-none-any.whl")
    monkeypatch.delenv("FASTPIPO_RTMLIB_WHEEL")
    monkeypatch.setenv("FASTPIPO_BENCH_DATA", str(tmp_path))
    monkeypatch.setattr(rtmlib_reference, "_cached", None)
    assert rtmlib_reference.load().rtmpose is not None


def test_available_memory_is_unknown_not_zero_without_proc_meminfo(monkeypatch):
    """A host without /proc/meminfo (macOS, Windows) must not make every memory-guarded reference look infeasible."""
    import builtins
    import math

    from benchmarks.harness import compare

    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            raise OSError("no meminfo")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.delattr(os, "sysconf", raising=False)
    value = compare.available_gb()
    assert value > 0.0 and (math.isinf(value) or value > 1.0)
