"""The Colab driver (benchmarks/colab.py) against a stand-in for Google's `colab` command: no network, no VM."""

import json
import sys

import pytest

pytest.importorskip("benchmarks.harness.runner")
if sys.platform == "win32":
    pytest.skip("the colab command line supports Linux and macOS", allow_module_level=True)

from benchmarks import colab  # noqa: E402

FAKE = '''
import io, json, os, re, shutil, sys, tarfile
from pathlib import Path
state = Path(os.environ["FAKE_COLAB"])
verb, args = sys.argv[1], sys.argv[2:]
with open(state / "log", "a") as f:
    f.write(verb + "\\n")
vm = state / "vm"
if verb == "new":
    vm.mkdir()
elif verb == "stop":
    shutil.rmtree(vm)
elif verb == "upload":
    shutil.copy(args[2], vm / Path(args[3]).name)
elif verb == "download":
    if not (vm / "out.tar.gz").exists():
        sys.exit(1)
    shutil.copy(vm / "out.tar.gz", args[3])
elif verb == "exec":
    command = re.search(r"Popen\\((\\[.*?\\]),", sys.stdin.read()).group(1)
    command = eval(command)
    if "setup" in command:
        print("name   level   suites   needs")
        for n in ("toy.a", "toy.b", "toy.c"):
            print(f"{n:44} kernel       full         cpu")
    elif "bench" in command:
        name = command[-1]
        if (state / "lost").exists() and name == "toy.b":
            (vm / "out.tar.gz").unlink()
            sys.exit(1)
        run = {"benchmarks": [], "skipped": [], "errors": []}
        if (vm / "out.tar.gz").exists():
            with tarfile.open(vm / "out.tar.gz") as tar:
                run = json.load(tar.extractfile("run.json"))
        run["errors" if name == "toy.c" else "benchmarks"].append({"name": name})
        data = json.dumps(run).encode()
        with tarfile.open(vm / "out.tar.gz", "w:gz") as tar:
            info = tarfile.TarInfo("run.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        sys.exit(name == "toy.c")
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "fake_colab.py"
    script.write_text(FAKE)
    monkeypatch.setenv("FAKE_COLAB", str(tmp_path))
    monkeypatch.setattr(colab, "_need_clean_tree", lambda: None)
    return tmp_path, [sys.executable, str(script)]


def test_full_runs_every_benchmark_and_stops_the_vm(fake):
    state, command = fake
    assert colab.full(state / "out", command, "L4", []) == 1  # toy.c failed; the others are there
    assert colab.recorded(state / "out") == {"toy.a", "toy.b"} and colab.failed(state / "out") == {"toy.c"}
    log = (state / "log").read_text().split()
    assert log[0] == "new" and log[-1] == "stop" and log.count("download") == 3


def test_full_goes_on_after_a_lost_vm(fake):
    state, command = fake
    (state / "lost").touch()
    with pytest.raises(SystemExit, match="toy.b left no result"):
        colab.full(state / "out", command, "L4", [])
    assert colab.recorded(state / "out") == {"toy.a"}
    assert (state / "log").read_text().split()[-1] == "stop"
    (state / "lost").unlink()
    (state / "log").unlink()
    colab.full(state / "out", command, "L4", ["toy.a", "toy.b"])
    assert colab.recorded(state / "out") == {"toy.a", "toy.b"}
    assert (state / "log").read_text().split().count("download") == 1  # toy.a was not measured again


def _run(path, ours, cpu="CPU"):
    path.mkdir()
    (path / "run.json").write_text(json.dumps({"environment": {"cpu": cpu, "logical_cpus": 12, "gpu": "L4"}}))
    stats = {"fpp_array": {"median_ms": ours}, "sahi_numba": {"median_ms": 10.0}}
    (path / "toy.a.json").write_text(json.dumps({"benchmark": "toy.a", "cases": [{"name": "n1", "stats": stats}]}))
    return path


def test_compare_reads_the_spread_of_the_ratios(tmp_path, capsys):
    a, b, c = _run(tmp_path / "a", 2.0), _run(tmp_path / "b", 2.1), _run(tmp_path / "c", 4.0)
    assert colab.compare([a, b]) == 0
    assert colab.compare([a, b, c]) == 1
    assert "toy.a / n1 / fpp_array vs sahi_numba" in capsys.readouterr().out
    assert colab.compare([a, _run(tmp_path / "d", 2.0, cpu="Other")]) == 1


def test_full_needs_the_license_flag(tmp_path):
    with pytest.raises(SystemExit, match="accept-license"):
        colab.main(["full", "--out", str(tmp_path / "x")])
