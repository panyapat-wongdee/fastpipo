#!/usr/bin/env python
"""Run the benchmarks on a Google Colab VM with Google's `colab` command line (`pip install google-colab-cli`).

    python benchmarks/colab.py trial --out DIR [--runs 3]        # the quick suite on fresh VMs: do they agree?
    python benchmarks/colab.py compare RUN_DIR RUN_DIR...        # the spread of the ratios between runs
    python benchmarks/colab.py full --out DIR --accept-license   # the full suite, one benchmark at a time

Published numbers come from here, not from a private machine. The committed state of this checkout is sent as a git
bundle, so it need not be pushed. `full` downloads the results after every benchmark: after a lost VM, the same command
goes on with what is missing, and refuses a VM with another CPU or GPU. VMs use the compute units of the signed-in
account; each is stopped at the end, also after an error (`colab sessions` and `colab stop` when this script was killed).
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VM = "/content"
_REMOTE = """import os, subprocess, sys
os.environ["FASTPIPO_BENCH_MACHINE"] = {machine!r}
p = subprocess.Popen({command!r}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
for line in p.stdout:
    print(line, end="", flush=True)
sys.exit(p.wait())
"""


class Session:
    """One Colab VM. ``colab`` is the command, as a list (options such as ``--auth=adc`` included)."""

    def __init__(self, colab: list[str], name: str, gpu: str):
        self.colab, self.name, self.gpu = colab, name, gpu

    def __enter__(self):
        subprocess.run([*self.colab, "new", "-s", self.name, "--gpu", self.gpu], check=True)
        return self

    def __exit__(self, *exc):
        subprocess.run([*self.colab, "stop", "-s", self.name], check=False)

    def sh(self, *command: str) -> tuple[int, str]:
        """Run ``command`` on the VM, showing its output as it comes. Returns its exit code and output."""
        code = _REMOTE.format(machine=f"Google Colab, {self.gpu} runtime", command=list(command))
        p = subprocess.Popen([*self.colab, "exec", "-s", self.name, "--timeout", "0"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, errors="replace")
        p.stdin.write(code)
        p.stdin.close()
        lines = []
        for line in p.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        return p.wait(), "".join(lines)

    def upload(self, local: Path, remote: str) -> None:
        subprocess.run([*self.colab, "upload", "-s", self.name, str(local), remote], check=True)

    def results(self, out: Path) -> bool:
        """Download the run directory into ``out``. False when there is nothing to download."""
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "out.tar.gz"
            done = subprocess.run([*self.colab, "download", "-s", self.name, f"{VM}/out.tar.gz", str(local)], check=False)
            if done.returncode or not local.is_file():
                return False
            out.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local) as tar:
                tar.extractall(out, filter="data")
        return True

    def setup(self, suite: str) -> str:
        """The checkout and its environment on the VM. Returns the output (it ends with the list of the suite)."""
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "repo.bundle"
            _git("bundle", "create", "-q", str(bundle), "HEAD")
            self.upload(bundle, f"{VM}/repo.bundle")
        for command in (("git", "clone", "-q", f"{VM}/repo.bundle", f"{VM}/fastpipo"), self.vm("setup", suite)):
            code, text = self.sh(*command)
            if code:
                raise SystemExit(f"{' '.join(command)} failed on the VM (exit {code})")
        return text

    @staticmethod
    def vm(*args: str) -> tuple[str, ...]:
        return ("python3", f"{VM}/fastpipo/benchmarks/colab_vm.py", *args)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def _need_clean_tree() -> None:
    if _git("status", "--porcelain"):
        raise SystemExit("commit first: the VM measures the committed state, and the run records its commit")


def recorded(out: Path) -> set[str]:
    """The benchmarks whose result (or skip) the run directory holds. One that failed is tried again."""
    path = out / "run.json"
    if not path.is_file():
        return set()
    run = json.loads(path.read_text(encoding="utf-8"))
    return {e["name"] for key in ("benchmarks", "skipped") for e in run.get(key, [])}


def failed(out: Path) -> set[str]:
    path = out / "run.json"
    return {e["name"] for e in json.loads(path.read_text(encoding="utf-8")).get("errors", [])} if path.is_file() else set()


def full(out: Path, colab: list[str], gpu: str, only: list[str]) -> int:
    _need_clean_tree()
    code = 0
    with Session(colab, "fastpipo-full", gpu) as vm:
        listed = re.findall(r"^([a-z_0-9]+(?:\.[a-z_0-9]+)+) +(?:kernel|postprocess|end_to_end) ", vm.setup("full"), re.M)
        names = [n for n in listed if (not only or n in only) and n not in recorded(out)]
        print(f"{len(names)} of {len(listed)} benchmarks to run", flush=True)
        if (out / "run.json").is_file():
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "out.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    for path in sorted(out.glob("*.json")):
                        tar.add(path, arcname=path.name)
                vm.upload(archive, f"{VM}/out.tar.gz")
        for i, name in enumerate(names, 1):
            print(f"== {i}/{len(names)} {name}", flush=True)
            status, _ = vm.sh(*vm.vm("bench", name))
            code = code or int(status != 0)
            if not vm.results(out) or name not in recorded(out) | failed(out):
                raise SystemExit(f"{name} left no result (a lost VM or other hardware; see above). The results so far are "
                                 f"in {out}; the same command goes on from them")
    print(f"results: {out}; failed: {', '.join(sorted(failed(out))) or 'none'}")
    return code


def trial(out: Path, colab: list[str], gpu: str, runs: int) -> int:
    _need_clean_tree()
    dirs = []
    for i in range(1, runs + 1):
        target = out / f"trial{i}"
        dirs.append(target)
        if (target / "run.json").is_file():
            continue
        with Session(colab, f"fastpipo-trial{i}", gpu) as vm:
            vm.setup("quick")
            vm.sh(*vm.vm("bench", "--suite", "quick"))
            if not vm.results(target):
                raise SystemExit(f"trial {i} left no result")
    return compare(dirs)


def ratios(run_dir: Path) -> dict[tuple[str, str, str], float]:
    """(benchmark, case, FastPiPo variant against its reference) -> reference median over FastPiPo median, one thread."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from benchmarks.harness.page import _pairs

    out = {}
    for path in sorted(run_dir.glob("*.json")):
        if path.name == "run.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for case in data["cases"]:
            stats = case.get("stats") or {}
            for ours, refs in _pairs(case).items():
                for ref in [refs] if isinstance(refs, str) else refs:
                    if ours in stats and ref in stats and stats[ours]["median_ms"]:
                        out[data["benchmark"], case["name"], f"{ours} vs {ref}"] = (
                            stats[ref]["median_ms"] / stats[ours]["median_ms"])
    return out


def compare(run_dirs: list[Path], limit: float = 0.10) -> int:
    """Print how far the ratios of several runs of one suite are apart. Exit code 1 when more than one case in ten has a
    run further than ``limit`` from the median of the runs, or when the hardware differs."""
    machines = []
    for d in run_dirs:
        env = json.loads((d / "run.json").read_text(encoding="utf-8"))["environment"]
        machines.append((env.get("cpu"), env.get("logical_cpus"), env.get("gpu")))
        print(f"{d}: {env.get('cpu')}, {env.get('logical_cpus')} logical CPUs, {env.get('memory_gib')} GiB, "
              f"GPU {env.get('gpu')}, load {env.get('loadavg')}")
    tables = [ratios(d) for d in run_dirs]
    keys = sorted(set.intersection(*(set(t) for t in tables)))
    if not keys:
        raise SystemExit("the runs share no case with a ratio")
    spread = {}
    for key in keys:
        values = [t[key] for t in tables]
        middle = statistics.median(values)
        spread[key] = max(abs(v - middle) / middle for v in values)
    apart = [k for k in keys if spread[k] > limit]
    print(f"{len(keys)} ratios; furthest run from the median of the runs: median {statistics.median(spread.values()):.1%}, "
          f"worst {max(spread.values()):.1%}; {len(apart)} beyond {limit:.0%}")
    for key in sorted(apart, key=spread.get, reverse=True)[:20]:
        print(f"  {spread[key]:6.1%}  {' / '.join(key)}: {', '.join(f'{t[key]:.2f}x' for t in tables)}")
    same = len(set(machines)) == 1
    if not same:
        print("the hardware differs between the runs")
    return 0 if same and len(apart) <= len(keys) / 10 else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("trial", "full"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True, help="where the results go")
        p.add_argument("--gpu", default="L4")
        p.add_argument("--colab", type=shlex.split, default=["colab"], help="the command, e.g. 'colab --auth=adc'")
        if name == "trial":
            p.add_argument("--runs", type=int, default=3)
        else:
            p.add_argument("names", nargs="*", metavar="NAME", help="only these benchmarks (default: the full suite)")
            p.add_argument("--accept-license", action="store_true",
                           help="you have read and accept the licenses and terms in benchmarks/DATA.md")
    p = sub.add_parser("compare")
    p.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.command == "compare":
        return compare(args.run_dirs)
    if args.command == "trial":
        return trial(args.out, args.colab, args.gpu, args.runs)
    if not args.accept_license:
        raise SystemExit("the full suite downloads datasets and models: read benchmarks/DATA.md, then add --accept-license")
    return full(args.out, args.colab, args.gpu, args.names)


if __name__ == "__main__":
    sys.exit(main())
