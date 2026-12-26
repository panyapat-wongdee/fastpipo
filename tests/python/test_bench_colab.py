"""The Colab driver (benchmarks/colab.py) against a stand-in for Google's `colab` command: no network, no VM."""

import json
import shlex
import subprocess
import sys

import pytest

pytest.importorskip("benchmarks.harness.runner")
if sys.platform == "win32":
    pytest.skip("the colab command line supports Linux and macOS", allow_module_level=True)

from benchmarks import colab  # noqa: E402

FAKE = '''
import os, re, shutil, sys, time
from pathlib import Path
state = Path(os.environ["FAKE_COLAB"])
verb, args = sys.argv[1], sys.argv[2:]
with open(state / "log", "a") as f:
    f.write(verb + "\\n")
def flag(name):
    """Take one from the counter in the file, if there is one."""
    path = state / name
    left = int(path.read_text()) if path.exists() else 0
    path.write_text(str(max(left - 1, 0)))
    return left > 0
vm = state / "vm"
if verb == "new":
    if flag("busy"):
        sys.exit("[colab] Backend returned HTTP 503 while allocating L4.")
    vm.mkdir()
    (state / "new").write_text(" ".join(args))
elif verb == "sessions":
    print("[fastpipo-full] gpu-l4 | Hardware: L4" if vm.exists() else "[colab] No active sessions found on server.")
elif verb == "stop":
    shutil.rmtree(vm)
elif verb == "upload":
    shutil.copy(args[2], args[3])
elif verb == "download":
    if not Path(args[2]).exists():
        sys.exit(1)
    shutil.copy(args[2], args[3])
elif verb == "exec":
    code = sys.stdin.read()
    if flag("drop_before"):
        sys.exit("RuntimeError: Connection was lost.")
    exec(code, {})
    sys.stdout.flush()
    if flag("hang_after"):  # the real command does not always end after a lost connection
        time.sleep(60)
'''

FAKE_VM = '''
import io, json, os, sys, tarfile, time
from pathlib import Path
state, archive = Path(os.environ["FAKE_COLAB"]), Path(os.environ["FAKE_COLAB"]) / "vm" / "out.tar.gz"
with open(state / "ran", "a") as f:
    f.write(sys.argv[-1] + "\\n")
with open(state / "args", "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
(state / "machine").write_text(os.environ["FASTPIPO_BENCH_MACHINE"])
if sys.argv[1] == "setup":
    if (state / "broken").exists():
        sys.exit(1)
    print("name   level   suites   needs")
    for n in ("toy.a", "toy.b", "toy.c"):
        print(f"{n:44} kernel       full         cpu", flush=True)
        time.sleep(0.1)
else:
    name = sys.argv[-1]
    if (state / "lost").exists() and name == "toy.b":
        archive.unlink()
        sys.exit(1)
    run = {"benchmarks": [], "skipped": [], "errors": []}
    if archive.exists():
        with tarfile.open(archive) as tar:
            run = json.load(tar.extractfile("run.json"))
    run["errors" if name == "toy.c" else "benchmarks"].append({"name": name})
    data = json.dumps(run).encode()
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("run.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    sys.exit(name == "toy.c")
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """The stand-in runs the code it is given, in a directory that takes the place of /content."""
    script, vm_script = tmp_path / "fake_colab.py", tmp_path / "fake_vm.py"
    script.write_text(FAKE)
    vm_script.write_text(FAKE_VM)
    monkeypatch.setenv("FAKE_COLAB", str(tmp_path))
    monkeypatch.setattr(colab, "VM", str(tmp_path / "vm"))
    monkeypatch.setattr(colab, "POLL", 0.1)
    monkeypatch.setattr(colab, "ANSWER", 5)
    monkeypatch.setattr(colab.Session, "vm", staticmethod(lambda *args: (sys.executable, str(vm_script), *args)))
    monkeypatch.setattr(colab, "_need_clean_tree", lambda: None)
    checkout = tmp_path / "checkout"  # its own: the wheel tests run on a copy of tests/ and benchmarks/ without git
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", str(checkout)], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "empty"], cwd=checkout, check=True)
    monkeypatch.setattr(colab, "ROOT", checkout)
    return tmp_path, [sys.executable, str(script)]


def test_full_runs_every_benchmark_and_stops_the_vm(fake):
    state, command = fake
    assert colab.full(state / "out", command, "L4", []) == 1  # toy.c failed; the others are there
    assert colab.recorded(state / "out") == {"toy.a", "toy.b"} and colab.failed(state / "out") == {"toy.c"}
    log = (state / "log").read_text().split()
    assert log[:2] == ["sessions", "new"] and log[-1] == "stop" and log.count("download") == 3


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


def test_lost_connections_neither_lose_nor_repeat_a_command(fake):
    state, command = fake
    (state / "drop_before").write_text("3")
    (state / "hang_after").write_text("2")
    colab.ANSWER = 2
    assert colab.full(state / "out", command, "L4", ["toy.a", "toy.b"]) == 0
    assert colab.recorded(state / "out") == {"toy.a", "toy.b"}
    assert (state / "ran").read_text().split() == ["full", "toy.a", "toy.b"]


def test_named_benchmarks_run_in_the_given_order(fake):
    state, command = fake
    colab.full(state / "out", command, "L4", ["toy.b", "toy.a"])
    assert (state / "ran").read_text().split() == ["full", "toy.b", "toy.a"]


def test_again_measures_recorded_benchmarks_at_the_present_commit(fake):
    state, command = fake
    assert colab.full(state / "out", command, "L4", ["toy.a", "toy.b"]) == 0
    (state / "ran").unlink()
    (state / "args").unlink()
    assert colab.full(state / "out", command, "L4", ["toy.b"], again=True) == 0
    assert (state / "ran").read_text().split() == ["full", "toy.b"]
    assert "--allow-other-commit" in (state / "args").read_text().splitlines()[-1]  # the run holds another commit
    for names, out in (([], "out"), (["toy.b"], "nothing")):
        with pytest.raises(SystemExit, match="--again"):
            colab.full(state / out, command, "L4", names, again=True)


def test_the_default_runtime_is_a_t4_with_high_ram(fake, monkeypatch):
    state, command = fake
    colab.main(["full", "--out", str(state / "out"), "--accept-license", "--colab", shlex.join(command), "toy.a"])
    assert (state / "new").read_text() == "-s fastpipo-full --gpu T4 --high-mem"
    assert (state / "machine").read_text() == "Google Colab, T4 High-RAM runtime"


def test_waits_for_a_free_gpu_only_when_asked(fake):
    state, command = fake
    (state / "busy").write_text("2")
    with pytest.raises(SystemExit, match="no L4"):
        colab.full(state / "out", command, "L4", ["toy.a"])
    assert not (state / "vm").exists()
    assert colab.full(state / "out", command, "L4", ["toy.a"], wait=1.0) == 0


def test_keep_leaves_the_vm_on_after_an_error_and_uses_it_again(fake):
    state, command = fake
    (state / "broken").touch()
    with pytest.raises(SystemExit, match="setup full failed"):
        colab.full(state / "out", command, "L4", ["toy.a"], keep=True)
    assert (state / "vm").exists()
    (state / "broken").unlink()
    assert colab.full(state / "out", command, "L4", ["toy.a"], keep=True) == 0
    assert (state / "log").read_text().split().count("new") == 1
    assert not (state / "vm").exists()  # stopped when the run is complete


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
