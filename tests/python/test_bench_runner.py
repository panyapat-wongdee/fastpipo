"""The benchmark registry and runner (benchmarks/harness/registry.py, runner.py, benchmarks/run.py)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.harness import inputs, registry, runner
from benchmarks.harness.registry import Case, benchmark

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def reg():
    with registry.isolated():
        yield registry.REGISTRY


def _toy_case(name="toy", fail=False):
    calls = {"a": 0, "b": 0}

    def check():
        if fail:
            raise AssertionError("boxes differ")
        return "equal"

    return Case(
        name=name,
        config={"n": 3},
        variants={"fastpipo": lambda: calls.__setitem__("a", calls["a"] + 1),
                  "reference": lambda: calls.__setitem__("b", calls["b"] + 1)},
        check=check,
    )


def test_registry_rejects_duplicates(reg):
    @benchmark(name="x.one", level="kernel")
    def one(ctx):
        return []

    with pytest.raises(ValueError, match="x.one"):

        @benchmark(name="x.one", level="kernel")
        def again(ctx):
            return []


def test_quick_requires_cpu_only(reg):
    with pytest.raises(ValueError, match="quick"):

        @benchmark(name="x.gpu", level="end_to_end", needs=("gpu",), suites=("quick",))
        def gpu(ctx):
            return []

    with pytest.raises(ValueError, match="quick"):

        @benchmark(name="x.data", level="kernel", needs=("cpu", "visdrone-det-val"), suites=("quick",))
        def data(ctx):
            return []

    @benchmark(name="x.cpu", level="kernel", suites=("quick",))
    def cpu(ctx):
        return []

    assert reg["x.cpu"].suites == ("quick", "full")


def test_run_writes_reports(reg, tmp_path):
    @benchmark(name="toy.a", level="kernel", params={"repeats": 5, "warmup": 1}, smoke_params={"n": 1},
               notes="a note")
    def a(ctx):
        return [_toy_case("c1"), _toy_case("c2")]

    @benchmark(name="toy.b", level="postprocess")
    def b(ctx):
        return [_toy_case()]

    out = tmp_path / "run"
    code = runner.run_benchmarks([reg["toy.a"], reg["toy.b"]], out_dir=out, mode="smoke", device="cpu", cli_params={})
    assert code == 0
    meta = json.loads((out / "run.json").read_text())
    assert meta["mode"] == "smoke" and meta["environment"]["python"]
    assert {b["name"] for b in meta["benchmarks"]} == {"toy.a", "toy.b"}
    a_json = json.loads((out / "toy.a.json").read_text())
    assert a_json["level"] == "kernel" and a_json["notes"] == "a note"
    assert [c["name"] for c in a_json["cases"]] == ["c1", "c2"]
    case = a_json["cases"][0]
    assert case["check"] == "equal"
    assert set(case["stats"]) == {"fastpipo", "reference"}
    assert case["stats"]["fastpipo"]["n"] == 1  # a smoke run takes one sample


def test_run_timed_mode_uses_params(reg, tmp_path):
    @benchmark(name="toy.t", level="kernel", params={"repeats": 4, "warmup": 1})
    def t(ctx):
        assert ctx.params["repeats"] == 4 and not ctx.smoke
        return [_toy_case()]

    out = tmp_path / "run"
    assert runner.run_benchmarks([reg["toy.t"]], out_dir=out, mode="full", device="cpu", cli_params={}) == 0
    stats = json.loads((out / "toy.t.json").read_text())["cases"][0]["stats"]
    assert stats["fastpipo"]["n"] == 4


def test_run_skips_missing_input(reg, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(inputs, "available", lambda source_id: False)

    @benchmark(name="toy.needs", level="end_to_end", needs=("cpu", "visdrone-det-val"))
    def needs(ctx):
        raise AssertionError("must not run")

    out = tmp_path / "run"
    code = runner.run_benchmarks([reg["toy.needs"]], out_dir=out, mode="full", device="cpu", cli_params={})
    text = capsys.readouterr().out
    assert code == 0
    assert "toy.needs" in text and "visdrone-det-val" in text
    assert "python benchmarks/run.py fetch visdrone-det-val --accept-license" in text
    assert not (out / "toy.needs.json").exists()
    meta = json.loads((out / "run.json").read_text())
    assert meta["skipped"] == [{"name": "toy.needs", "missing": ["visdrone-det-val"]}]


def test_run_mismatch_exits_nonzero(reg, tmp_path, capsys):
    @benchmark(name="toy.bad", level="kernel")
    def bad(ctx):
        return [_toy_case("broken", fail=True), _toy_case("fine")]

    @benchmark(name="toy.good", level="kernel")
    def good(ctx):
        return [_toy_case()]

    out = tmp_path / "run"
    code = runner.run_benchmarks([reg["toy.bad"], reg["toy.good"]], out_dir=out, mode="smoke", device="cpu",
                                 cli_params={})
    text = capsys.readouterr().out
    assert code == 1
    assert "toy.bad" in text and "broken" in text and "boxes differ" in text
    assert (out / "toy.good.json").exists()  # the other benchmarks still run
    bad_json = json.loads((out / "toy.bad.json").read_text())
    by_name = {c["name"]: c for c in bad_json["cases"]}
    assert by_name["broken"]["check"].startswith("mismatch") and "stats" not in by_name["broken"]
    assert by_name["fine"]["check"] == "equal"


def test_run_error_in_benchmark_exits_nonzero(reg, tmp_path, capsys):
    @benchmark(name="toy.err", level="kernel")
    def err(ctx):
        raise RuntimeError("boom")

    out = tmp_path / "run"
    code = runner.run_benchmarks([reg["toy.err"]], out_dir=out, mode="smoke", device="cpu", cli_params={})
    assert code == 1 and "boom" in capsys.readouterr().out


def test_out_dir_exists_refused(reg, tmp_path):
    @benchmark(name="toy.o", level="kernel")
    def o(ctx):
        return [_toy_case()]

    out = tmp_path / "run"
    out.mkdir()
    with pytest.raises(SystemExit, match="exists"):
        runner.run_benchmarks([reg["toy.o"]], out_dir=out, mode="smoke", device="cpu", cli_params={})


def test_select_by_glob_and_suite(reg):
    @benchmark(name="merge.a", level="kernel", suites=("quick",))
    def a(ctx):
        return []

    @benchmark(name="merge.b", level="kernel")
    def b(ctx):
        return []

    @benchmark(name="fusion.c", level="kernel")
    def c(ctx):
        return []

    assert [x.name for x in runner.select(suite="quick")] == ["merge.a"]
    assert [x.name for x in runner.select(suite="full")] == ["fusion.c", "merge.a", "merge.b"]
    assert [x.name for x in runner.select(patterns=["merge.*"])] == ["merge.a", "merge.b"]
    with pytest.raises(SystemExit, match="nothing.*matches"):
        runner.select(patterns=["nope.*"])


def test_cli_list_runs():
    done = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "run.py"), "list"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_cases_are_built_lazily_one_at_a_time(reg, tmp_path):
    """A generator of cases is consumed case by case, so a big case can be freed before the next is built."""
    events = []

    def make(name):
        events.append(f"build:{name}")
        case = _toy_case(name)
        inner = case.check

        def check():
            events.append(f"check:{name}")
            return inner()

        case.check = check
        return case

    @benchmark(name="toy.lazy", level="kernel")
    def lazy(ctx):
        for name in ("a", "b"):
            yield make(name)

    out = tmp_path / "run"
    assert runner.run_benchmarks([reg["toy.lazy"]], out_dir=out, mode="smoke", device="cpu", cli_params={}) == 0
    assert events == ["build:a", "check:a", "build:b", "check:b"]
    assert [c["name"] for c in json.loads((out / "toy.lazy.json").read_text())["cases"]] == ["a", "b"]


def test_case_overrides_repeats_and_warmup(reg, tmp_path):
    @benchmark(name="toy.slow", level="kernel", params={"repeats": 6, "warmup": 1})
    def slow(ctx):
        case = _toy_case("slow")
        case.repeats, case.warmup = 2, 0
        return [case]

    out = tmp_path / "run"
    runner.run_benchmarks([reg["toy.slow"]], out_dir=out, mode="full", device="cpu", cli_params={})
    case = json.loads((out / "toy.slow.json").read_text())["cases"][0]
    assert case["stats"]["fastpipo"]["n"] == 2 and case["repeats"] == 2 and case["warmup"] == 0


def test_case_extra_is_recorded(reg, tmp_path):
    @benchmark(name="toy.extra", level="kernel")
    def extra(ctx):
        case = _toy_case()
        case.extra = lambda: {"infeasible": {"sahi_numba": {"seconds": 61.0}}}
        return [case]

    out = tmp_path / "run"
    runner.run_benchmarks([reg["toy.extra"]], out_dir=out, mode="smoke", device="cpu", cli_params={})
    case = json.loads((out / "toy.extra.json").read_text())["cases"][0]
    assert case["extra"]["infeasible"]["sahi_numba"]["seconds"] == 61.0


def test_case_without_variants_records_only_its_check(reg, tmp_path):
    @benchmark(name="toy.skipped", level="kernel")
    def skipped(ctx):
        return [Case("big", {"n": 10**6}, {}, check=lambda: "skipped:reference took 61 s (> 60 s)")]

    out = tmp_path / "run"
    assert runner.run_benchmarks([reg["toy.skipped"]], out_dir=out, mode="full", device="cpu", cli_params={}) == 0
    case = json.loads((out / "toy.skipped.json").read_text())["cases"][0]
    assert case["check"].startswith("skipped:") and "stats" not in case


def test_skip_hint_names_the_fetchable_sources_of_a_derived_input(reg, tmp_path, capsys, monkeypatch):
    from benchmarks.harness import catalogue
    from benchmarks.harness.catalogue import Recipe, Source

    base = Source(id="toy-src", name="t", version="1", kind="dataset", url="https://x/y", license="L", license_url="u",
                  citation="", sha256="0" * 64, size_bytes=1, fetch="auto")
    derived_ = Source(id="toy-derived", name="d", version="1", kind="derived", url="", license="L", license_url="u",
                      citation="", sha256="", size_bytes=0, fetch="auto",
                      recipe=Recipe(sources=("toy-src",), builder="x:y"))
    monkeypatch.setattr(catalogue, "CATALOGUE", {"toy-src": base, "toy-derived": derived_})
    monkeypatch.setenv("FASTPIPO_BENCH_DATA", str(tmp_path / "empty"))

    @benchmark(name="toy.d", level="kernel", needs=("cpu", "toy-derived"))
    def d(ctx):
        raise AssertionError("must not run")

    runner.run_benchmarks([reg["toy.d"]], out_dir=tmp_path / "run", mode="full", device="cpu", cli_params={})
    text = capsys.readouterr().out
    assert "python benchmarks/run.py fetch toy-src --accept-license" in text and "fetch toy-derived" not in text


def test_param_values_are_parsed_as_numbers_and_lists():
    from benchmarks import run as cli

    assert cli._parse_params(["repeats=5", "thr=0.5", "name=abc", "sizes=2000,20000", "sets=seam,uniform"]) == {
        "repeats": 5, "thr": 0.5, "name": "abc", "sizes": (2000, 20000), "sets": ("seam", "uniform")}
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        cli._parse_params(["oops"])


def test_a_single_value_override_of_a_list_parameter_stays_a_list(reg):
    @benchmark(name="toy.lists", level="kernel", params={"sizes": (500, 2000), "shapes": ("1x2", "3x4"), "repeats": 5})
    def lists(ctx):
        return []

    got = runner.effective_params(reg["toy.lists"], "full", {"sizes": 1000, "shapes": "9x9", "repeats": 2})
    assert got["sizes"] == (1000,) and got["shapes"] == ("9x9",) and got["repeats"] == 2
    got = runner.effective_params(reg["toy.lists"], "full", {"sizes": (1, 2)})
    assert got["sizes"] == (1, 2)


def test_smoke_runs_every_case_once_even_when_a_case_asks_for_more(reg, tmp_path):
    @benchmark(name="toy.stubborn", level="kernel", params={"repeats": 9})
    def stubborn(ctx):
        case = _toy_case()
        case.repeats, case.warmup = 5, 3
        return [case]

    out = tmp_path / "run"
    runner.run_benchmarks([reg["toy.stubborn"]], out_dir=out, mode="smoke", device="cpu", cli_params={})
    case = json.loads((out / "toy.stubborn.json").read_text())["cases"][0]
    assert case["stats"]["fastpipo"]["n"] == 1 and case["repeats"] == 1 and case["warmup"] == 0


def test_an_unknown_param_key_is_an_error(reg):
    @benchmark(name="toy.p", level="kernel", params={"repeats": 3})
    def p(ctx):
        return []

    with pytest.raises(SystemExit, match="unknown parameter 'repeat'.*repeats"):
        runner.check_cli_params([reg["toy.p"]], {"repeat": 2})
    runner.check_cli_params([reg["toy.p"]], {"repeats": 2})


def test_benchmark_names_are_file_names_and_cases_have_names(reg):
    for bad in ("", "a/b", "a b", "../x", "UPPER.case"):
        with pytest.raises(ValueError, match="name"):

            @benchmark(name=bad, level="kernel")
            def bad_one(ctx):
                return []

    with pytest.raises(ValueError, match="name"):
        Case("", {}, {})


def test_two_runs_racing_for_one_out_dir_get_a_message_not_a_traceback(reg, tmp_path, monkeypatch):
    @benchmark(name="toy.r", level="kernel")
    def r(ctx):
        return [_toy_case()]

    out = tmp_path / "run"
    out.mkdir()
    monkeypatch.setattr(Path, "exists", lambda self: False)  # the check passed, then the other run made the directory
    with pytest.raises(SystemExit, match="exists"):
        runner.run_benchmarks([reg["toy.r"]], out_dir=out, mode="smoke", device="cpu", cli_params={})


def test_every_need_of_every_benchmark_is_a_known_input():
    """A typo in `needs` would skip the benchmark silently with a fetch hint for an id `fetch` rejects."""
    from benchmarks.harness.catalogue import CATALOGUE

    runner.load_suites()
    unknown = {(b.name, n) for b in registry.REGISTRY.values() for n in b.needs if n not in ("cpu", "gpu", *CATALOGUE)}
    assert not unknown, sorted(unknown)


def test_the_readme_claim_table_names_only_registered_benchmarks():
    """benchmarks/README.md is the checklist the v0.19 measurement works from: its benchmark names must run."""
    import re

    runner.load_suites()
    text = (ROOT / "benchmarks" / "README.md").read_text(encoding="utf-8")
    claims = text.split("## Claims and where they are measured", 1)[1]
    names = set(re.findall(r"`((?:merge|tiling|obb|fusion|preprocess|masks|keypoints|top_down|ultralytics)\.[a-z0-9_.]+)`", claims))
    assert names, "the claim table names no benchmark"
    missing = sorted(n for n in names if n not in registry.REGISTRY)
    assert not missing, missing


# --- v0.19: load and GPU conditions per benchmark, updating a run directory ---------------------------------------

GPU_CSV = "0, GPU-aaa, 3\n1, GPU-bbb, 97\n"
APPS_CSV = "GPU-aaa, 4242, 900\nGPU-bbb, 777, 15000\n"


def _fake_smi(gpu_csv=GPU_CSV, apps_csv=APPS_CSV):
    def fake_run(cmd, *args, **kwargs):
        if cmd[0] != "nvidia-smi":
            raise AssertionError(cmd)
        out = gpu_csv if any(a.startswith("--query-gpu") for a in cmd) else apps_csv
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    return fake_run


def test_conditions_shape(monkeypatch):
    from benchmarks.harness import report

    monkeypatch.setattr(report.subprocess, "run", _fake_smi())
    monkeypatch.setattr(report.os, "getpid", lambda: 4242)
    monkeypatch.setattr(report, "loadavg", lambda: (1.5, 1.0, 0.5))
    c = report.conditions()
    assert isinstance(c["time"], float) and c["loadavg"] == (1.5, 1.0, 0.5)
    assert c["gpus"] == [{"index": 0, "utilization": 3, "other_processes": []},
                         {"index": 1, "utilization": 97, "other_processes": [{"pid": 777, "used_memory_mib": 15000}]}]


def test_conditions_without_nvidia_smi(monkeypatch):
    from benchmarks.harness import report

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(report.subprocess, "run", missing)
    assert report.conditions()["gpus"] is None


def _cond(load, foreign_on=(), util=50, pid=9):
    """GPUs 0 and 1; a GPU in ``foreign_on`` has another program's process ``pid`` and ``util`` percent use."""
    return {"time": 1.0, "loadavg": (load, 0.0, 0.0),
            "gpus": [{"index": i, "utilization": util if i in foreign_on else 0,
                      "other_processes": [{"pid": pid, "used_memory_mib": 10}] if i in foreign_on else []}
                     for i in (0, 1)]}


def test_busy_thresholds(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert runner.QUIET_LOADAVG == 4.0
    assert runner.busy(_cond(4.0), _cond(4.0), "cpu") == []
    reasons = runner.busy(_cond(1.0), _cond(4.01), "cpu")
    assert len(reasons) == 1 and "4.01" in reasons[0]
    assert runner.busy(_cond(1.0, foreign_on=(1,)), _cond(1.0), "cuda:0") == []
    assert runner.busy(_cond(1.0, foreign_on=(0,)), _cond(1.0), "cuda:0")
    assert runner.busy(_cond(1.0, foreign_on=(0,)), _cond(1.0), "cpu") == []  # a CPU benchmark checks load only
    # an idle resident process (memory held, no compute) does not make the GPU busy; one that computes or arrives does
    assert runner.QUIET_GPU_UTIL == 10
    idle = _cond(1.0, foreign_on=(0,), util=0)
    assert runner.busy(idle, idle, "cuda:0") == []
    assert runner.busy(_cond(1.0, foreign_on=(0,), util=10), idle, "cuda:0") == []
    assert runner.busy(_cond(1.0, foreign_on=(0,), util=11), idle, "cuda:0")
    assert runner.busy(idle, _cond(1.0, foreign_on=(0,), util=0, pid=10), "cuda:0")  # a new process during the run
    assert runner.busy(_cond(1.0), _cond(1.0, foreign_on=(0,), util=0), "cuda:0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert runner.busy(_cond(1.0, foreign_on=(1,)), _cond(1.0), "cuda:0")
    assert runner.busy(_cond(1.0, foreign_on=(0,)), _cond(1.0), "cuda:0") == []


def _fixed_git(commit="abc1234", dirty=False):
    def fake(*args):
        if args[:1] == ("rev-parse",):
            return commit
        if args[:1] == ("status",):
            return " M x" if dirty else ""
        return None

    return fake


def _two_toys():
    @benchmark(name="toy.u1", level="kernel")
    def u1(ctx):
        return [_toy_case()]

    @benchmark(name="toy.u2", level="kernel")
    def u2(ctx):
        return [_toy_case()]


def test_written_conditions_hold_no_process_ids(reg, tmp_path, monkeypatch):
    """Process ids tell a new process from an old one during the run; the files count processes and their memory."""
    from benchmarks.harness import report

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(runner, "SETTLE_SECONDS", 0.0)
    monkeypatch.setattr(runner, "cuda_sync", lambda: None)
    samples = iter([_cond(1.0, foreign_on=(1,), pid=31337), _cond(1.0, foreign_on=(0, 1), pid=31338)])
    monkeypatch.setattr(report, "conditions", lambda: next(samples))

    @benchmark(name="toy.pids", level="kernel")
    def pids(ctx):
        return [_toy_case()]

    runner.run_benchmarks(runner.select(["toy.pids"]), out_dir=tmp_path / "out", mode="smoke", device="cuda:0",
                          cli_params={})
    text = (tmp_path / "out" / "toy.pids.json").read_text()
    data = json.loads(text)
    assert "pid" not in text.replace("toy.pids", "") and "3133" not in text
    assert data["conditions"]["start"]["gpus"][1]["other_processes"] == [{"used_memory_mib": 10}]
    assert any("started during the benchmark" in r and "10 MiB" in r for r in data["conditions"]["busy"])


def test_default_run_directory_does_not_name_the_host(tmp_path, monkeypatch):
    import hashlib
    import socket

    name = runner.default_out_dir(tmp_path, "quick").name
    assert name.endswith("-quick")
    assert hashlib.sha256(socket.gethostname().encode()).hexdigest()[:8] not in name


def test_update_replaces_one_benchmark(reg, tmp_path, monkeypatch):
    import os
    import time as _time

    from benchmarks.harness import report

    monkeypatch.setattr(report, "_git", _fixed_git())
    _two_toys()
    out = tmp_path / "run"
    assert runner.run_benchmarks([reg["toy.u1"], reg["toy.u2"]], out_dir=out, mode="smoke", device="cpu",
                                 cli_params={}) == 0
    first = json.loads((out / "toy.u1.json").read_text())
    assert set(first["conditions"]) == {"start", "end", "gpu", "gpu_known", "busy"}
    for name in ("toy.u1", "toy.u2"):
        os.utime(out / f"{name}.json", (1.0, 1.0))
    _time.sleep(0.01)
    assert runner.run_benchmarks([reg["toy.u1"]], out_dir=out, mode="smoke", device="cpu", cli_params={},
                                 update=True) == 0
    assert (out / "toy.u1.json").stat().st_mtime > 1.0
    assert (out / "toy.u2.json").stat().st_mtime == 1.0
    meta = json.loads((out / "run.json").read_text())
    assert sorted(b["name"] for b in meta["benchmarks"]) == ["toy.u1", "toy.u2"]
    assert len(meta["updates"]) == 1
    upd = meta["updates"][0]
    assert upd["names"] == ["toy.u1"] and upd["git_commit"] == "abc1234" and upd["git_dirty"] is False
    assert {"started", "finished", "loadavg_end"} <= set(upd)


@pytest.mark.parametrize("commit,dirty", [("fff0000", False), ("abc1234", True)])
def test_update_refuses_other_commit(reg, tmp_path, monkeypatch, commit, dirty):
    from benchmarks.harness import report

    monkeypatch.setattr(report, "_git", _fixed_git())
    _two_toys()
    out = tmp_path / "run"
    runner.run_benchmarks([reg["toy.u1"]], out_dir=out, mode="smoke", device="cpu", cli_params={})
    monkeypatch.setattr(report, "_git", _fixed_git(commit, dirty))
    with pytest.raises(SystemExit, match="commit|dirty"):
        runner.run_benchmarks([reg["toy.u1"]], out_dir=out, mode="smoke", device="cpu", cli_params={}, update=True)
    assert runner.run_benchmarks([reg["toy.u1"]], out_dir=out, mode="smoke", device="cpu", cli_params={},
                                 update=True, allow_other_commit=True) == 0
    assert json.loads((out / "run.json").read_text())["updates"][0]["git_commit"] == commit


def test_update_with_benchmarks_the_run_lacks_continues_it(reg, tmp_path, monkeypatch):
    """A long run made in parts (one VM session after another) is one run, not a run with reruns."""
    from benchmarks.harness import report

    monkeypatch.setattr(report, "_git", _fixed_git())
    _two_toys()
    out = tmp_path / "out"
    run = dict(out_dir=out, mode="smoke", device="cpu", cli_params={})
    assert runner.run_benchmarks(runner.select(["toy.u1"]), **run) == 0
    first = json.loads((out / "run.json").read_text())
    assert runner.run_benchmarks(runner.select(["toy.u2"]), update=True, **run) == 0
    both = json.loads((out / "run.json").read_text())
    assert [b["name"] for b in both["benchmarks"]] == ["toy.u1", "toy.u2"]
    assert "updates" not in both and both["started"] == first["started"] and both["finished"] >= first["finished"]
    assert runner.run_benchmarks(runner.select(["toy.u2"]), update=True, **run) == 0  # this one is a rerun
    assert [u["names"] for u in json.loads((out / "run.json").read_text())["updates"]] == [["toy.u2"]]


@pytest.mark.parametrize("field, value", [("cpu", "Another CPU"), ("logical_cpus", 1234), ("gpu", "Another GPU")])
def test_update_refuses_another_machine(reg, tmp_path, monkeypatch, field, value):
    from benchmarks.harness import report

    monkeypatch.setattr(report, "_git", _fixed_git())
    _two_toys()
    out = tmp_path / "out"
    run = dict(out_dir=out, mode="smoke", device="cpu", cli_params={})
    assert runner.run_benchmarks(runner.select(["toy.u1"]), **run) == 0
    record = json.loads((out / "run.json").read_text())
    record["environment"][field] = value
    (out / "run.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match=str(value)):
        runner.run_benchmarks(runner.select(["toy.u2"]), update=True, **run)
    assert not (out / "toy.u2.json").exists()


def test_update_needs_an_existing_run(reg, tmp_path):
    _two_toys()
    with pytest.raises(SystemExit, match="run.json"):
        runner.run_benchmarks([reg["toy.u1"]], out_dir=tmp_path / "none", mode="smoke", device="cpu", cli_params={},
                              update=True)


def test_run_refuses_existing_dir_without_update(reg, tmp_path, monkeypatch):
    from benchmarks.harness import report

    monkeypatch.setattr(report, "_git", _fixed_git())
    _two_toys()
    out = tmp_path / "run"
    runner.run_benchmarks([reg["toy.u1"]], out_dir=out, mode="smoke", device="cpu", cli_params={})
    with pytest.raises(SystemExit, match="exists"):
        runner.run_benchmarks([reg["toy.u1"]], out_dir=out, mode="smoke", device="cpu", cli_params={})


def test_ultralytics_postprocess_check_holds_above_300_rows():
    """The v0.19 full run found this benchmark comparing `merge_tiles` at its default `max_det` (1000 since v0.18) with
    the reference at 300: equal below 300 kept rows (the smoke size), different above."""
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    runner.load_suites()
    bench = registry.REGISTRY["ultralytics.postprocess.synthetic"]
    params = {**bench.params, "datasets": ("uniform",), "sizes": (1000,)}
    ctx = registry.Context(params=params, device="cpu", smoke=True, data=inputs.path)
    case = next(iter(bench.fn(ctx)))
    assert case.check() == "equal"


def test_gpu_state_unknown_is_recorded(reg, tmp_path, monkeypatch):
    """Without nvidia-smi, or with CUDA_VISIBLE_DEVICES holding UUIDs, nothing is known about the GPU: the record
    says so instead of reporting it quiet."""
    from benchmarks.harness import report

    monkeypatch.setattr(report, "conditions", lambda: {"time": 1.0, "loadavg": (1.0, 1.0, 1.0), "gpus": None})
    monkeypatch.setattr(runner, "_settle", lambda device: None)
    monkeypatch.setattr(report, "_git", _fixed_git())
    _two_toys()
    out = tmp_path / "run"
    runner.run_benchmarks([reg["toy.u1"]], out_dir=out, mode="smoke", device="cuda:0", cli_params={})
    cond = json.loads((out / "toy.u1.json").read_text())["conditions"]
    assert cond["gpu_known"] is False
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-31299b54")
    assert runner.gpu_index("cuda:0") is None


def test_gpu_benchmark_settles_before_the_start_sample(reg, tmp_path, monkeypatch):
    """The start sample comes after the previous benchmark's GPU work has finished, so FastPiPo's own leftover use does
    not count against an idle process of another program."""
    from benchmarks.harness import report

    calls = []
    monkeypatch.setattr(runner, "_settle", lambda device: calls.append(("settle", device)))
    monkeypatch.setattr(report, "conditions", lambda: calls.append(("sample",)) or
                        {"time": 1.0, "loadavg": (1.0, 1.0, 1.0), "gpus": []})
    monkeypatch.setattr(report, "_git", _fixed_git())
    _two_toys()
    runner.run_benchmarks([reg["toy.u1"]], out_dir=tmp_path / "run", mode="smoke", device="cuda:0", cli_params={})
    assert calls[:2] == [("settle", "cuda:0"), ("sample",)]


def test_update_records_library_versions(reg, tmp_path, monkeypatch):
    from benchmarks.harness import report

    monkeypatch.setattr(report, "_git", _fixed_git())
    _two_toys()
    out = tmp_path / "run"
    runner.run_benchmarks([reg["toy.u1"]], out_dir=out, mode="smoke", device="cpu", cli_params={})
    runner.run_benchmarks([reg["toy.u1"]], out_dir=out, mode="smoke", device="cpu", cli_params={}, update=True)
    upd = json.loads((out / "run.json").read_text())["updates"][0]
    assert upd["libs"]["numpy"] and upd["python"]


def test_fastpipo_variants_are_timed_at_one_thread_and_at_the_default(reg, tmp_path):
    import fastpipo as fpp

    seen = {"fastpipo": [], "reference": []}

    @benchmark(name="toy.threads", level="kernel", params={"repeats": 2, "warmup": 0})
    def t(ctx):
        return [Case("c", {}, {"fastpipo": lambda: seen["fastpipo"].append(fpp.get_num_threads()),
                               "reference": lambda: seen["reference"].append(fpp.get_num_threads())},
                     check=lambda: "equal")]

    out = tmp_path / "run"
    fpp.set_num_threads(3)  # the run's default is the count in force when it starts
    try:
        assert runner.run_benchmarks([reg["toy.threads"]], out_dir=out, mode="full", device="cpu", cli_params={}) == 0
        assert fpp.get_num_threads() == 3  # restored afterwards
    finally:
        from fastpipo import _core

        _core.reset_num_threads()
    case = json.loads((out / "toy.threads.json").read_text())["cases"][0]
    default = 3
    assert case["fastpipo_threads"] == {"default": default}
    assert set(case["stats"]) == {"fastpipo", "reference"}  # the existing keys are the 1-thread rows
    assert set(case["stats_default_threads"]) == {"fastpipo"}  # references are timed once
    assert set(seen["reference"]) == {1}
    assert seen["fastpipo"].count(1) == 2 and seen["fastpipo"].count(default) >= 2
    env = json.loads((out / "run.json").read_text())["environment"]
    assert env["fastpipo_threads_default"] == default
    assert env["available_physical_cores"] >= 1


def test_a_run_at_the_default_of_one_thread_times_the_second_count_at_the_cores_capped_at_8(reg, tmp_path, monkeypatch):
    """FastPiPo's default is 1 (v0.21); a run without FASTPIPO_NUM_THREADS or an explicit setting still times every
    FastPiPo variant at the count the guide measures: the physical cores available, at most 8."""
    import fastpipo as fpp
    from fastpipo import _core

    seen = []

    @benchmark(name="toy.threads1", level="kernel", params={"repeats": 2, "warmup": 0})
    def t(ctx):
        return [Case("c", {}, {"fastpipo": lambda: seen.append(fpp.get_num_threads())}, check=lambda: "equal")]

    monkeypatch.delenv("FASTPIPO_NUM_THREADS", raising=False)
    monkeypatch.setattr(_core, "available_physical_cores", lambda: 6)
    _core.reset_num_threads()
    assert fpp.get_num_threads() == 1
    out = tmp_path / "run"
    try:
        assert runner.run_benchmarks([reg["toy.threads1"]], out_dir=out, mode="full", device="cpu", cli_params={}) == 0
        assert fpp.get_num_threads() == 1  # left as the run found it
    finally:
        _core.reset_num_threads()
    case = json.loads((out / "toy.threads1.json").read_text())["cases"][0]
    assert case["fastpipo_threads"] == {"default": 6}
    assert set(seen) == {1, 6}
    assert json.loads((out / "run.json").read_text())["environment"]["fastpipo_threads_default"] == 6


def test_both_thread_counts_are_interleaved_with_the_references(reg, tmp_path):
    """Load drift on a shared machine must hit every row of a case alike: the default-thread rows are timed in the
    same rotation as the 1-thread rows and the references, not in a block afterwards."""
    import fastpipo as fpp

    calls = []

    @benchmark(name="toy.interleave", level="kernel", params={"repeats": 4, "warmup": 0})
    def t(ctx):
        return [Case("c", {}, {"fastpipo": lambda: calls.append(("fpp", fpp.get_num_threads())),
                               "reference": lambda: calls.append(("ref", fpp.get_num_threads()))},
                     check=lambda: "equal")]

    fpp.set_num_threads(3)
    try:
        assert runner.run_benchmarks([reg["toy.interleave"]], out_dir=tmp_path / "run", mode="full", device="cpu",
                                     cli_params={}) == 0
    finally:
        from fastpipo import _core

        _core.reset_num_threads()
    first_default = calls.index(("fpp", 3))
    last_one = max(i for i, c in enumerate(calls) if c == ("fpp", 1))
    assert first_default < last_one, calls
    assert {c for c in calls if c[0] == "ref"} == {("ref", 1)}


def test_a_paired_variant_is_timed_at_both_thread_counts_whatever_its_name(reg, tmp_path):
    """The keys of ``pairs`` are FastPiPo variants (each has a reference); names such as ``array_native`` count."""
    import fastpipo as fpp

    @benchmark(name="toy.pairs", level="end_to_end", params={"repeats": 2, "warmup": 0})
    def t(ctx):
        return [Case("c", {}, {"array_native": lambda: None, "sahi_numba": lambda: None},
                     check=lambda: "equal", pairs={"array_native": "sahi_numba"})]

    fpp.set_num_threads(3)
    try:
        runner.run_benchmarks([reg["toy.pairs"]], out_dir=tmp_path / "run", mode="full", device="cpu", cli_params={})
    finally:
        from fastpipo import _core

        _core.reset_num_threads()
    case = json.loads((tmp_path / "run" / "toy.pairs.json").read_text())["cases"][0]
    assert set(case["stats_default_threads"]) == {"array_native"}


def test_the_two_thread_counts_of_a_variant_have_the_same_neighbours(reg, tmp_path):
    """The previous call (its cache contents, threads it left) changes a short call's time, so the 1-thread and the
    default-thread call of a variant must follow the same variants equally often: they sit next to each other in the
    rotation, in the order that keeps both members' predecessors balanced."""
    import collections

    import fastpipo as fpp

    calls = []

    @benchmark(name="toy.neighbours", level="kernel", params={"repeats": 12, "warmup": 0})
    def t(ctx):
        return [Case("c", {}, {"fastpipo": lambda: calls.append(f"fpp@{fpp.get_num_threads()}"),
                               "reference": lambda: calls.append("ref")}, check=lambda: "equal")]

    fpp.set_num_threads(3)
    try:
        runner.run_benchmarks([reg["toy.neighbours"]], out_dir=tmp_path / "run", mode="full", device="cpu",
                              cli_params={})
    finally:
        from fastpipo import _core

        _core.reset_num_threads()
    before = {name: collections.Counter() for name in ("fpp@1", "fpp@3")}
    for prev, cur in zip(calls, calls[1:]):
        if cur in before:
            before[cur][prev] += 1
    assert abs(before["fpp@1"]["ref"] - before["fpp@3"]["ref"]) <= 1, before
    assert before["fpp@1"]["ref"] + before["fpp@3"]["ref"] == 6, before  # the pair follows the reference in half the repeats
