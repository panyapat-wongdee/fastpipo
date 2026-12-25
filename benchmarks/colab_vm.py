#!/usr/bin/env python
"""The part of the Colab run that happens on the VM (benchmarks/colab.py sends it there; standard library only).

    python benchmarks/colab_vm.py setup quick|full     # environment, FastPiPo built from this checkout, inputs (full)
    python benchmarks/colab_vm.py bench NAME... | --suite quick

It also works by hand in a Colab notebook, from a clone of the repository: run the two commands in cells with ``!``, then
download ``out.tar.gz``. `setup full` accepts the licenses that `run.py fetch` shows; read benchmarks/DATA.md first.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent  # /content on Colab: the environment, the inputs and the results live next to the checkout
PYTHON = ROOT / "venv" / "bin" / "python"
DATA = ROOT / "data"
OUT = ROOT / "out"

DRIVE_FILES = {  # catalogue id -> (Google Drive id, file name); `run.py fetch` verifies the checksums
    "thumos14-actionformer-checkpoint": ("1isG3bc1dG5-llBRFCivJwz_7c_b0XDcY", "thumos_pretrained.tar.gz"),
    "thumos14-i3d-features": ("1zt2eoldshf99vJMDuu8jqxda55dCyhZP", "thumos.tar.gz"),
}
MONAI = "monai-lung-nodule-bundle"


def environment() -> dict:
    """The kernel's environment without what points at Colab's own Python packages."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "MPLBACKEND", "VIRTUAL_ENV")}
    env.update(FASTPIPO_BENCH_DATA=str(DATA), PYTHONUNBUFFERED="1")
    env.setdefault("FASTPIPO_BENCH_MACHINE", "Google Colab")
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"  # else the 3D detector runs out of a T4's memory
    return env


def sh(*cmd, check=True) -> int:
    print("+", *cmd, flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=REPO, env=environment(), check=check).returncode


def setup(suite: str) -> None:
    sh("nvidia-smi", check=False)
    if shutil.which("uv") is None:
        sh(sys.executable, "-m", "pip", "install", "-q", "uv")
    requirements = "requirements-bench.txt" if suite == "full" else "benchmarks/requirements-quick.txt"
    install = ("uv", "pip", "install", "-q", "--python", PYTHON)
    if not PYTHON.exists():
        sh("uv", "venv", "-q", "--python", "3.12", ROOT / "venv")
    sh(*install, "-r", requirements)
    sh(*install, "--build-constraints", "requirements-build.txt", REPO)
    if suite == "full":
        sh(PYTHON, "-c", "import torch; print(torch.__version__, torch.cuda.get_device_name(0), "
                         "torch.ones(2, device='cuda').sum().item())")  # fails here, not after the downloads
        sh(*install, "gdown", "setuptools")
        fetch()
    sh(PYTHON, "benchmarks/run.py", "list", "--suite", suite)


def fetch() -> None:
    """Every input. One that cannot be fetched is reported and its benchmarks are skipped; the others still run."""
    fetch_cmd = (PYTHON, "benchmarks/run.py", "fetch")
    for source, (drive_id, name) in DRIVE_FILES.items():
        (DATA / source).mkdir(parents=True, exist_ok=True)
        if not (DATA / source / ".ok").exists():
            sh(PYTHON, "-m", "gdown", drive_id, "-O", DATA / source / name, check=False)
        sh(*fetch_cmd, source, check=False)
    if not (DATA / MONAI / ".ok").exists():
        (DATA / MONAI).mkdir(parents=True, exist_ok=True)
        sh(PYTHON, "-c", "import sys; sys.path.insert(0, '.'); from benchmarks.harness.nd_models import monai_bundle; "
                         "monai_bundle().download('lung_nodule_ct_detection', version='0.6.9', bundle_dir=sys.argv[1])",
           DATA / MONAI, check=False)
    sh(*fetch_cmd, MONAI, check=False)
    sh(*fetch_cmd, "--all", "--accept-license", check=False)


def settle(limit: float = 2.5, timeout: float = 90.0) -> None:
    """Wait until the load of the previous benchmark has mostly left the 1-minute load average (above 4 the runner
    calls the machine busy)."""
    end = time.monotonic() + timeout
    while os.getloadavg()[0] > limit and time.monotonic() < end:
        time.sleep(5)


def bench(args: list[str]) -> int:
    """Run the named benchmarks into the one run directory (continuing it) and pack it for the download."""
    archive = ROOT / "out.tar.gz"
    if archive.exists() and not OUT.exists():  # an earlier VM's results, uploaded to go on from
        with tarfile.open(archive) as tar:
            tar.extractall(OUT, filter="data")
    settle()
    update = ("--update",) if (OUT / "run.json").exists() else ()
    code = sh(PYTHON, "benchmarks/run.py", "run", *args, "--out", OUT, *update, check=False)
    if OUT.exists():
        with tarfile.open(archive, "w:gz") as tar:
            for path in sorted(OUT.glob("*.json")):
                tar.add(path, arcname=path.name)
    return code


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "setup" and argv[1] in ("quick", "full"):
        setup(argv[1])
        return 0
    if len(argv) >= 2 and argv[0] == "bench":
        return bench(argv[1:])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
