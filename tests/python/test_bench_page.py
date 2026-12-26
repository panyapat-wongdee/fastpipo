"""The benchmark page builder (benchmarks/harness/page.py): results and run metadata to Markdown, nothing typed by hand."""

import json

from benchmarks.harness import page, registry
from benchmarks.harness.registry import Case, benchmark


def stats(median, p95=None):
    return {"median_ms": median, "p95_ms": p95 or median * 1.1, "mean_ms": median, "min_ms": median, "n": 5,
            "noisy": (p95 or 0) > 3 * median}


def write_run(path, *, mode="full", benchmarks=None, cpu="Toy CPU", gpu=None, commit="abc1234"):
    path.mkdir(parents=True)
    (path / "run.json").write_text(json.dumps({
        "mode": mode, "device": "cpu", "started": 1.0, "finished": 2.0,
        "environment": {"cpu": cpu, "logical_cpus": 8, "gpu": gpu, "platform": "Linux-x", "python": "3.12.1",
                        "fastpipo_version": "0.17.0", "git_commit": commit, "git_dirty": False,
                        "libs": {"numpy": "2.0.0", "torch": None}, "loadavg": [0.5, 0.4, 0.3], "loadavg_end": [0.6, 0.4, 0.3],
                        "numba_threads": 1, "torch_threads": 1},
        "benchmarks": [{"name": n, "level": b["level"], "cases": len(b["cases"]), "ok": True}
                       for n, b in (benchmarks or {}).items()],
        "skipped": [], "errors": [], "inputs": [{"id": "toy-data", "sha256": "f" * 64}]}))
    for name, b in (benchmarks or {}).items():
        (path / f"{name}.json").write_text(json.dumps({"benchmark": name, "level": b["level"], "notes": b.get("notes", ""),
                                                       "mode": mode, "config": {}, "cases": b["cases"]}))


BENCH = {"merge.toy.kernel": {"level": "kernel", "notes": "A note about limits.", "cases": [
    {"name": "uniform_500", "check": "equal", "stats": {"sahi_numba_kernel": stats(10.0), "fpp_array": stats(2.0)}},
    {"name": "uniform_2000", "check": "ambiguous:3", "stats": {"ref_a": stats(9.0), "ref_b": stats(30.0),
                                                                 "fpp_a": stats(3.0, 20.0), "fpp_b": stats(5.0)},
     "pairs": {"fpp_a": "ref_a", "fpp_b": "ref_b"}},
    {"name": "huge", "check": "skipped:reference took 61 s (> 60 s)"},
]}}


def test_page_shows_machine_versions_and_the_one_machine_sentence(tmp_path):
    write_run(tmp_path / "r1", benchmarks=BENCH, cpu="Fancy Xeon", gpu="Toy GPU")
    text = page.render_page([tmp_path / "r1"])
    assert "Fancy Xeon" in text and "Toy GPU" in text and "0.17.0" in text and "abc1234" in text
    assert "single machine" in text.lower() and "not final" in text.lower()
    assert "toy-data" in text and "f" * 12 in text  # the inputs used, by id and checksum prefix


def test_page_names_the_machine_label_and_memory(tmp_path):
    write_run(tmp_path / "r1", benchmarks=BENCH, cpu="Toy CPU", gpu="Toy GPU")
    path = tmp_path / "r1" / "run.json"
    run = json.loads(path.read_text())
    run["environment"].update(machine="Google Colab, L4 runtime", memory_gib=52.9)
    path.write_text(json.dumps(run))
    text = page.render_page([tmp_path / "r1"])
    assert "- machine: Google Colab, L4 runtime: Toy CPU, 8 logical CPUs, 52.9 GiB memory, GPU Toy GPU, " in text


def test_page_ratios_from_pairs_and_a_single_reference(tmp_path):
    write_run(tmp_path / "r1", benchmarks=BENCH)
    text = page.render_page([tmp_path / "r1"])
    assert "5.0×" in text  # sahi_numba_kernel 10 ms over the one FastPiPo variant, 2 ms
    assert "3.0×" in text and "6.0×" in text  # 9 / 3 and 30 / 5 from the pairs
    assert "A note about limits." in text
    assert "ambiguous:3" in text and "skipped:reference took 61 s" in text


def test_page_a_variant_can_have_several_references(tmp_path):
    many = {"merge.toy.many": {"level": "kernel", "cases": [
        {"name": "c", "check": "equal", "stats": {"fpp": stats(1.0), "sahi": stats(4.0), "powerboxes": stats(2.0)},
         "pairs": {"fpp": ["sahi", "powerboxes"]}}]}}
    write_run(tmp_path / "r1", benchmarks=many)
    text = page.render_page([tmp_path / "r1"])
    assert "4.0× vs `sahi`" in text and "2.0× vs `powerboxes`" in text


def test_page_marks_noisy_samples(tmp_path):
    write_run(tmp_path / "r1", benchmarks=BENCH)
    assert "†" in page.render_page([tmp_path / "r1"])  # fpp_a: p95 20 ms over a 3 ms median


def test_page_smoke_run_has_no_ratios(tmp_path):
    write_run(tmp_path / "r1", mode="smoke", benchmarks=BENCH)
    text = page.render_page([tmp_path / "r1"])
    assert "smoke run" in text.lower() and "not a measurement" in text.lower()
    assert "×" not in text


def test_page_mismatch_is_flagged(tmp_path):
    bad = {"merge.toy.bad": {"level": "kernel", "cases": [
        {"name": "broken", "check": "mismatch: boxes differ"}]}}
    write_run(tmp_path / "r1", benchmarks=bad)
    assert "mismatch: boxes differ" in page.render_page([tmp_path / "r1"])


def test_page_without_runs_lists_the_registered_benchmarks():
    with registry.isolated():

        @benchmark(name="toy.listed", level="kernel", needs=("cpu", "toy-data"), suites=("full",))
        def listed(ctx):
            return [Case("x", {}, {})]

        @benchmark(name="toy.quick", level="postprocess", suites=("quick",))
        def quick(ctx):
            return []

        text = page.render_page([])
    assert "toy.listed" in text and "toy-data" in text and "toy.quick" in text
    assert "python benchmarks/run.py run --suite quick" in text


def test_page_is_deterministic(tmp_path):
    write_run(tmp_path / "r1", benchmarks=BENCH)
    assert page.render_page([tmp_path / "r1"]) == page.render_page([tmp_path / "r1"])


def test_page_check(tmp_path):
    with registry.isolated():
        out = tmp_path / "README.md"
        out.write_text(page.render_page([], out=out), encoding="utf-8")
        assert page.check(out, []) is True
        out.write_text("stale", encoding="utf-8")
        assert page.check(out, []) is False


def test_case_pairs_are_recorded_by_the_runner(tmp_path):
    from benchmarks.harness import runner

    with registry.isolated() as reg:

        @benchmark(name="toy.paired", level="kernel")
        def paired(ctx):
            return [Case("c", {}, {"fpp_x": lambda: None, "ref_x": lambda: None}, pairs={"fpp_x": "ref_x"})]

        runner.run_benchmarks([reg["toy.paired"]], out_dir=tmp_path / "run", mode="smoke", device="cpu", cli_params={})
    case = json.loads((tmp_path / "run" / "toy.paired.json").read_text())["cases"][0]
    assert case["pairs"] == {"fpp_x": "ref_x"}


def test_page_and_data_files_are_utf8_whatever_the_locale(tmp_path):
    """The page has × and †: on Windows the locale encoding would write another file than CI compares with."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    code = ("import sys; from pathlib import Path; from benchmarks.harness import page, data_md; "
            "run = Path(sys.argv[1]); page.write(run / 'page.md', [run / 'r1']); "
            "data_md.write(run / 'data.md', {}); print('written')")
    write_run(tmp_path / "r1", benchmarks=BENCH)
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0", "LC_ALL": "C", "PYTHONPATH": str(root)}
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr[-600:]
    assert "×".encode("utf-8") in (tmp_path / "page.md").read_bytes()
    assert page.check(tmp_path / "page.md", [tmp_path / "r1"])


def test_page_says_where_the_sentence_under_a_heading_comes_from():
    text = page.render_page([])
    assert "registry" in text and "this run measured" in text


def _with_conditions(path, name, *, busy=(), gpu=1):
    data = json.loads((path / f"{name}.json").read_text())
    data["conditions"] = {"start": {"time": 1.0, "loadavg": [1.25, 1.0, 1.0], "gpus": None},
                          "end": {"time": 2.0, "loadavg": [2.5, 1.0, 1.0], "gpus": None},
                          "gpu": gpu, "busy": list(busy)}
    (path / f"{name}.json").write_text(json.dumps(data))


def test_page_shows_conditions_and_busy_warning(tmp_path):
    write_run(tmp_path / "r1", benchmarks=BENCH)
    _with_conditions(tmp_path / "r1", "merge.toy.kernel")
    text = page.render_page([tmp_path / "r1"])
    assert "Load average 1.2 → 2.5; GPU 1: alone" in text
    assert "**Busy" not in text
    _with_conditions(tmp_path / "r1", "merge.toy.kernel", busy=["load average 5.10 > 4.0 at the end"], gpu=None)
    text = page.render_page([tmp_path / "r1"])
    assert "Load average 1.2 → 2.5" in text and "GPU" not in text.split("Load average", 1)[1].split("\n", 1)[0]
    assert "**Busy machine: load average 5.10 > 4.0 at the end.**" in text


def test_page_lists_updates(tmp_path):
    write_run(tmp_path / "r1", benchmarks=BENCH)
    meta = json.loads((tmp_path / "r1" / "run.json").read_text())
    meta["updates"] = [{"names": ["merge.toy.kernel"], "started": 1765400000.0, "finished": 1765400100.0,
                        "git_commit": "def5678", "git_dirty": False, "fastpipo_version": "9.9.9", "loadavg_end": [1.0, 1.0, 1.0]}]
    (tmp_path / "r1" / "run.json").write_text(json.dumps(meta))
    text = page.render_page([tmp_path / "r1"])
    assert "- rerun: `merge.toy.kernel` at 2025-12-10 20:53 UTC (FastPiPo 9.9.9, commit def5678)" in text
    # a library with another version than in the run (FastPiPo's own is named already)
    meta["updates"][0]["libs"] = {**meta["environment"]["libs"], "sahi": "99.0", "fastpipo": "9.9.9"}
    (tmp_path / "r1" / "run.json").write_text(json.dumps(meta))
    assert "(FastPiPo 9.9.9, commit def5678, sahi 99.0)" in page.render_page([tmp_path / "r1"])


def test_page_names_idle_processes_of_other_programs(tmp_path):
    write_run(tmp_path / "r1", benchmarks=BENCH)
    data = json.loads((tmp_path / "r1" / "merge.toy.kernel.json").read_text())
    gpus = [{"index": 1, "utilization": 0, "other_processes": [{"pid": 7, "used_memory_mib": 900}]}]
    data["conditions"] = {"start": {"time": 1.0, "loadavg": [1.0, 1.0, 1.0], "gpus": gpus},
                          "end": {"time": 2.0, "loadavg": [1.0, 1.0, 1.0], "gpus": gpus}, "gpu": 1, "busy": []}
    (tmp_path / "r1" / "merge.toy.kernel.json").write_text(json.dumps(data))
    assert "GPU 1: idle processes of other programs (1, 900 MiB)" in page.render_page([tmp_path / "r1"])


def test_page_links_data_md_relative_to_where_it_is_written(tmp_path):
    """The committed run's page lives at docs/benchmarks.md, the empty page at benchmarks/results/README.md."""
    from pathlib import Path

    root = Path(page.__file__).resolve().parents[2]
    assert "[`DATA.md`](../DATA.md)" in page.render_page([], out=root / "benchmarks" / "results" / "README.md")
    assert "[`DATA.md`](../benchmarks/DATA.md)" in page.render_page([], out=root / "docs" / "benchmarks.md")
    out = root / "docs" / "benchmarks.md"
    out_text = page.render_page([], out=out)
    assert page.check(tmp_path / "missing.md", []) is False and isinstance(out_text, str)


def test_page_takes_notes_from_the_registered_benchmark(tmp_path):
    """Notes describe the benchmark, not one run: a committed run shows the current notes, so an old ratio quoted in
    the notes of the run's JSON never sits next to a table that contradicts it."""
    write_run(tmp_path / "r1", benchmarks={"toy.noted": {"level": "kernel", "notes": "old: 30x to 65x", "cases": []}})
    with registry.isolated():

        @benchmark(name="toy.noted", level="kernel", notes="What is measured, without a ratio.")
        def noted(ctx):
            return []

        text = page.render_page([tmp_path / "r1"])
    assert "What is measured, without a ratio." in text and "30x to 65x" not in text
    assert "old: 30x to 65x" in page.render_page([tmp_path / "r1"])  # not registered: the run's own notes


def test_registered_notes_quote_no_ratio():
    """The ratios live in the tables of a run; a note that quotes one goes stale with the next run."""
    import re

    from benchmarks.harness import runner

    runner.load_suites()
    pattern = re.compile(r"\b\d+(\.\d+)?x\b|×|\b\d+ times\b")
    stale = {b.name: b.notes for b in registry.REGISTRY.values() if pattern.search(b.notes or "")}
    assert not stale, stale


def test_page_says_when_the_gpu_state_is_unknown(tmp_path):
    write_run(tmp_path / "r1", benchmarks=BENCH)
    data = json.loads((tmp_path / "r1" / "merge.toy.kernel.json").read_text())
    data["conditions"] = {"start": {"time": 1.0, "loadavg": [1.0, 1.0, 1.0], "gpus": None},
                          "end": {"time": 2.0, "loadavg": [1.0, 1.0, 1.0], "gpus": None}, "gpu": 0, "gpu_known": False,
                          "busy": []}
    (tmp_path / "r1" / "merge.toy.kernel.json").write_text(json.dumps(data))
    text = page.render_page([tmp_path / "r1"])
    assert "GPU: unknown (no nvidia-smi record or an unmapped device)" in text and "alone" not in text


def test_a_page_written_outside_the_repository_links_data_md_on_github(tmp_path):
    """A relative link from outside the checkout means nothing, and on Windows a temporary directory on another drive
    has no relative path to it at all (os.path.relpath raises)."""
    text = page.render_page([], out=tmp_path / "page.md")
    assert "[`DATA.md`](https://github.com/panyapat-wongdee/fastpipo/blob/main/benchmarks/DATA.md)" in text


def test_page_shows_one_thread_and_default_thread_rows(tmp_path):
    bench = {"merge.toy.threads": {"level": "kernel", "cases": [
        {"name": "n_20000", "check": "equal", "stats": {"sahi_numba": stats(10.0), "fpp_array": stats(4.0)},
         "fastpipo_threads": {"default": 8}, "stats_default_threads": {"fpp_array": stats(2.0)}},
    ]}}
    write_run(tmp_path / "r", benchmarks=bench)
    text = page.render_page([tmp_path / "r"])
    assert "| `fpp_array` (1 thread) | 4 (4.4) | 2.5× vs `sahi_numba` |" in text
    assert "| `fpp_array` (8 threads) | 2 (2.2) | 5.0× vs `sahi_numba` |" in text
    assert "FastPiPo is single-threaded" not in text
    assert "1 thread and at a second thread count" in text


def test_page_labels_a_paired_variant_with_its_thread_count(tmp_path):
    bench = {"tiling.toy": {"level": "end_to_end", "cases": [
        {"name": "img", "check": "equal", "stats": {"sahi_numba": stats(10.0), "array_native": stats(5.0)},
         "pairs": {"array_native": "sahi_numba"}, "fastpipo_threads": {"default": 8},
         "stats_default_threads": {"array_native": stats(4.0)}},
    ]}}
    write_run(tmp_path / "r", benchmarks=bench)
    text = page.render_page([tmp_path / "r"])
    assert "| `array_native` (8 threads) | 4 (4.4) | 2.5× vs `sahi_numba` |" in text
