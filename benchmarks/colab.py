#!/usr/bin/env python
"""Run the benchmarks on a Google Colab VM with Google's `colab` command line (`pip install google-colab-cli`).

    python benchmarks/colab.py trial --out DIR [--runs 3]        # the quick suite on fresh VMs: do they agree?
    python benchmarks/colab.py compare RUN_DIR RUN_DIR...        # the spread of the ratios between runs
    python benchmarks/colab.py full --out DIR --accept-license   # the full suite, one benchmark at a time
    python benchmarks/colab.py full --out DIR --accept-license --again NAME...   # measure these again in that run

Published numbers come from here, not from a private machine. The committed state of this checkout is sent as a git
bundle, so it need not be pushed. `full` downloads the results after every benchmark: after a lost VM, the same command
goes on with what is missing, and refuses a VM with another CPU or GPU. `--wait HOURS` keeps asking when Colab has no
free GPU. VMs use the compute units of the signed-in account; each is stopped at the end, also after an error unless
`--keep` is given (`colab sessions` and `colab stop` when this script was killed). A VM that is still on is used again.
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
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VM = "/content"
POLL = 15.0  # seconds between two looks at a command that runs on the VM
ANSWER = 45.0  # seconds one short `colab exec` may take; after a lost connection it does not always end by itself
LOST = 600.0  # seconds without any answer after which the VM counts as lost
BUSY = re.compile(r"HTTP 50[234] while allocating|Allocation refused")  # no free GPU, or a session limit
MARK = "colab.py>"

# A command runs on the VM on its own, with its output in a file: the connection of `colab exec` drops now and then.
# Both snippets may run twice: starting looks for the log file first, reading changes nothing.
_START = """import os, subprocess
base = {base!r}
if not os.path.exists(base + ".log"):
    open(base + ".log", "w").close()
    subprocess.Popen(["sh", "-c", '"$@" > "$0.log" 2>&1; echo $? > "$0.tmp"; mv "$0.tmp" "$0.code"', base, *{command!r}],
                     env=dict(os.environ, FASTPIPO_BENCH_MACHINE={machine!r}), start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print({mark!r} + "{{}}")
"""
_READ = """import json, os
base = {base!r}
code = int(open(base + ".code").read()) if os.path.exists(base + ".code") else None
with open(base + ".log", "rb") as f:
    f.seek({offset})
    data = f.read(100000)
    code = None if f.read(1) else code
print({mark!r} + json.dumps({{"offset": {offset} + len(data), "text": data.decode("utf-8", "replace"), "code": code}}))
"""
_RUNNING = """import glob, json, os
logs = glob.glob({vm!r} + "/command-*.log")
print({mark!r} + json.dumps([p for p in logs if not os.path.exists(p[:-4] + ".code")]))
"""


class Session:
    """One Colab VM. ``colab`` is the command, as a list (options such as ``--auth=adc`` included)."""

    def __init__(self, colab: list[str], name: str, gpu: str, wait: float = 0.0, keep: bool = False,
                 high_mem: bool = False):
        self.colab, self.name, self.gpu, self.wait, self.keep = colab, name, gpu, wait, keep
        self.high_mem = high_mem
        self.commands = 0
        self.id = f"{time.time_ns():x}"  # a VM used again holds the files of the earlier commands

    def __enter__(self):
        there = subprocess.run([*self.colab, "sessions"], check=False, capture_output=True, text=True).stdout
        if f"[{self.name}]" in there:
            print(f"{self.name} is still on", flush=True)
            while self._answer(_RUNNING.format(vm=VM, mark=MARK)):  # two commands at once would spoil the times
                time.sleep(POLL)
            return self
        end = time.monotonic() + self.wait * 3600
        while True:
            command = [*self.colab, "new", "-s", self.name, "--gpu", self.gpu, *["--high-mem"][:self.high_mem]]
            new = subprocess.run(command, check=False, text=True, errors="replace", stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
            print(new.stdout, end="", flush=True)
            if new.returncode == 0:
                return self
            if not BUSY.search(new.stdout):
                self.stop()  # it may have been allocated all the same
                raise SystemExit(f"no {self.gpu} VM (exit {new.returncode})")
            if time.monotonic() >= end:
                raise SystemExit(f"no {self.gpu} VM is free; try later or with --wait HOURS")
            time.sleep(20 * POLL)

    def __exit__(self, kind, *exc):
        if kind is not None and self.keep:
            print(f"{self.name} is still on and uses compute units: run the same command again, or "
                  f"`colab stop -s {self.name}`", flush=True)
        else:
            self.stop()

    def stop(self) -> None:
        subprocess.run([*self.colab, "stop", "-s", self.name], check=False)

    def _answer(self, code: str) -> dict | list:
        """What the short snippet ``code`` prints after MARK, asked again when the connection was lost."""
        end = time.monotonic() + LOST
        while True:
            try:
                text = subprocess.run([*self.colab, "exec", "-s", self.name, "--timeout", str(int(ANSWER))], input=code,
                                      capture_output=True, text=True, errors="replace", timeout=ANSWER).stdout
            except subprocess.TimeoutExpired as e:
                text = (e.stdout or b"").decode("utf-8", "replace")
            for line in text.splitlines():
                if line.startswith(MARK):
                    try:
                        return json.loads(line[len(MARK):])
                    except ValueError:
                        break  # cut off
            if time.monotonic() >= end:
                raise SystemExit(f"the VM {self.name} does not answer")
            time.sleep(POLL)

    def sh(self, *command: str) -> tuple[int, str]:
        """Run ``command`` on the VM, showing its output as it comes. Returns its exit code and output."""
        self.commands += 1
        base = f"{VM}/command-{self.id}-{self.commands}"
        self._answer(_START.format(base=base, command=list(command), mark=MARK,
                                   machine=f"Google Colab, {self.gpu}{' High-RAM' * self.high_mem} runtime"))
        text, offset = [], 0
        while True:
            new = self._answer(_READ.format(base=base, offset=offset, mark=MARK))
            print(new["text"], end="", flush=True)
            text.append(new["text"])
            if new["code"] is not None:
                return new["code"], "".join(text)
            if new["offset"] == offset:
                time.sleep(POLL)
            offset = new["offset"]

    def upload(self, local: Path, remote: str) -> None:
        for left in (2, 1, 0):
            command = [*self.colab, "upload", "-s", self.name, str(local), remote]
            if not subprocess.run(command, check=left == 0).returncode:
                return
            time.sleep(POLL)

    def results(self, out: Path) -> bool:
        """Download the run directory into ``out``. False when there is nothing to download."""
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "out.tar.gz"
            for _ in range(3):
                command = [*self.colab, "download", "-s", self.name, f"{VM}/out.tar.gz", str(local)]
                if not subprocess.run(command, check=False).returncode and local.is_file():
                    break
                time.sleep(POLL)
            else:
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
        clone = f"rm -rf {VM}/fastpipo && git clone -q {VM}/repo.bundle {VM}/fastpipo"
        for command in (("sh", "-c", clone), self.vm("setup", suite)):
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


def full(out: Path, colab: list[str], gpu: str, only: list[str], wait: float = 0.0,
         keep: bool = False, high_mem: bool = False, again: bool = False) -> int:
    if again and not (only and (out / "run.json").is_file()):
        raise SystemExit("--again needs the names of the benchmarks and, as --out, the run that holds them")
    _need_clean_tree()
    code = 0
    with Session(colab, "fastpipo-full", gpu, wait, keep, high_mem) as vm:
        listed = re.findall(r"^([a-z_0-9]+(?:\.[a-z_0-9]+)+) +(?:kernel|postprocess|end_to_end) ", vm.setup("full"), re.M)
        names = [n for n in only or listed if n in listed and (again or n not in recorded(out))]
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
            status, _ = vm.sh(*vm.vm("bench", *(["--allow-other-commit"] if again else []), name))
            code = code or int(status != 0)
            if not vm.results(out) or name not in recorded(out) | failed(out):
                raise SystemExit(f"{name} left no result (a lost VM or other hardware; see above). The results so far are "
                                 f"in {out}; the same command goes on from them")
    print(f"results: {out}; failed: {', '.join(sorted(failed(out))) or 'none'}")
    return code


def trial(out: Path, colab: list[str], gpu: str, runs: int, wait: float = 0.0,
          high_mem: bool = False) -> int:
    _need_clean_tree()
    dirs = []
    for i in range(1, runs + 1):
        target = out / f"trial{i}"
        dirs.append(target)
        if (target / "run.json").is_file():
            continue
        with Session(colab, f"fastpipo-trial{i}", gpu, wait, high_mem=high_mem) as vm:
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
        p.add_argument("--gpu", default="T4")
        p.add_argument("--high-mem", action=argparse.BooleanOptionalAction, default=True,
                       help="the High-RAM shape of the runtime (8 CPUs and 50 GB with a T4)")
        p.add_argument("--colab", type=shlex.split, default=["colab"], help="the command, e.g. 'colab --auth=adc'")
        p.add_argument("--wait", type=float, default=0.0, metavar="HOURS", help="keep asking while no GPU is free")
        if name == "trial":
            p.add_argument("--runs", type=int, default=3)
        else:
            p.add_argument("names", nargs="*", metavar="NAME", help="only these, in this order (default: the full suite)")
            p.add_argument("--again", action="store_true",
                           help="measure the named ones also when the run holds them, at the present commit (it is recorded)")
            p.add_argument("--keep", action="store_true", help="leave the VM on after an error, to go on with it")
            p.add_argument("--accept-license", action="store_true",
                           help="you have read and accept the licenses and terms in benchmarks/DATA.md")
    p = sub.add_parser("compare")
    p.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.command == "compare":
        return compare(args.run_dirs)
    if args.command == "trial":
        return trial(args.out, args.colab, args.gpu, args.runs, args.wait, args.high_mem)
    if not args.accept_license:
        raise SystemExit("the full suite downloads datasets and models: read benchmarks/DATA.md, then add --accept-license")
    return full(args.out, args.colab, args.gpu, args.names, args.wait, args.keep, args.high_mem, args.again)


if __name__ == "__main__":
    sys.exit(main())
