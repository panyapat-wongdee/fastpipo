"""Machine and library record, and JSON reports (moved from bench_common.py; `env_info` made portable)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def loadavg():
    """The 1, 5 and 15 minute load averages, or None where the platform has none (Windows)."""
    getter = getattr(os, "getloadavg", None)
    if getter is None:
        return None
    try:
        return getter()
    except OSError:
        return None


def _smi(query: str) -> list[list[str]]:
    done = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                          check=True, timeout=30)
    return [[f.strip() for f in line.split(",")] for line in done.stdout.splitlines() if line.strip()]


def _gpus():
    """Per GPU: index, utilization in percent and the compute processes of other programs (this one excluded), or
    None where ``nvidia-smi`` is missing or fails."""
    try:
        gpus = _smi("--query-gpu=index,uuid,utilization.gpu")
        apps = _smi("--query-compute-apps=gpu_uuid,pid,used_memory")
        own = os.getpid()
        out = []
        for index, uuid, util in gpus:
            others = [{"pid": int(pid), "used_memory_mib": int(mem) if mem.isdigit() else None}
                      for g, pid, mem in apps if g == uuid and int(pid) != own]
            out.append({"index": int(index), "utilization": int(util) if util.isdigit() else None,
                        "other_processes": others})
    except (OSError, subprocess.SubprocessError, ValueError):  # no driver, a hung driver, an unexpected format
        return None
    return out


def conditions() -> dict:
    """What else the machine was doing at this moment: the load averages and, per GPU, its use by other processes."""
    return {"time": time.time(), "loadavg": loadavg(), "gpus": _gpus()}


def _cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _memory_gib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 2**20, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def env_info():
    """The machine and the versions of a run. The record is published: it names the hardware (and the label the operator
    gives the machine, ``FASTPIPO_BENCH_MACHINE``), never the host, its kernel build or its users."""
    import importlib.metadata as md

    def ver(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    info = {
        "python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}", "os": platform.system(),
        "machine": os.environ.get("FASTPIPO_BENCH_MACHINE") or None, "cpu": _cpu_name(), "memory_gib": _memory_gib(),
        "logical_cpus": os.cpu_count(), "loadavg": loadavg(),
        "libs": {n: ver(n) for n in ("sahi", "numba", "numpy", "torch", "torchvision", "ultralytics",
                                     "supervision", "shapely", "powerboxes", "fastpipo")},
        "fastpipo_version": ver("fastpipo"),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "numba_threads": None, "torch_threads": None, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": None,
    }
    try:
        import numba

        info["numba_threads"] = numba.config.NUMBA_NUM_THREADS
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        info["torch_threads"] = torch.get_num_threads()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return info


def start_report(config):
    return {"environment": env_info(), "config": config, "results": []}


def _default(obj):
    """NumPy scalars and arrays as numbers and lists; anything else as its string (the old reports did that)."""
    import numpy as np

    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_report(report, path):
    report["environment"]["loadavg_end"] = loadavg()
    return write_json(report, path)
