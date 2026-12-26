"""Render the benchmark page from run directories (no number is typed by hand).

``render_page(run_dirs)`` gives one section per run (machine, versions, inputs) and, per benchmark, a table of every case:
the equality check, each variant's median and p95 in ms, and for a FastPiPo variant the ratio of its reference's median to
its own (above 1 means FastPiPo is faster). A smoke run shows checks only. With no run directories the page lists the
registered benchmarks and the commands that make a run.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from . import registry

_FPP = re.compile(r"(^|_)(fpp|fastpipo)(_|$)", re.I)
HEADER = """# Benchmark results

All numbers on this page come from **a single machine** per run (named in each run's header) and are **not final**: one
machine, one small set of models and inputs, medians of a few to a few dozen runs. Synthetic sets are not evidence about real data. Every number carries its level: *kernel* is the algorithm core,
*postprocess* is the whole post-processing call, *end to end* includes model inference. Every FastPiPo variant is timed
at 1 thread and at a second thread count (each row says which; FastPiPo's default is 1 thread); thread counts of the
references are in each run header. Inputs and their licenses: [`DATA.md`]({data_link}). A `†` marks a case
whose p95 is more than three times its median (a noisy measurement). The sentence under a benchmark's heading is its
current description from the registry; the table is what this run measured.

Make a run with `python benchmarks/run.py run --suite quick` (CPU, about ten minutes, no downloads) or `--suite full`
(needs a GPU and the inputs of `python benchmarks/run.py fetch --all`), then `python benchmarks/run.py page <run directory>`.
"""


def is_fastpipo(name: str) -> bool:
    return bool(_FPP.search(name)) or name.lower().startswith("fastpipo")


def _fmt(s: dict) -> str:
    mark = "†" if s.get("noisy") else ""
    return f"{s['median_ms']:.3g} ({s['p95_ms']:.3g}){mark}"


def _pairs(case: dict) -> dict[str, str | list[str]]:
    """The FastPiPo variant -> reference mapping of a case: declared pairs, else every FastPiPo variant against the
    one reference when there is exactly one, else none (the medians are shown without a ratio)."""
    if case.get("pairs"):
        return case["pairs"]
    names = list(case.get("stats", {}))
    refs = [n for n in names if not is_fastpipo(n)]
    if len(refs) == 1:
        return {n: refs[0] for n in names if is_fastpipo(n)}
    return {}


def _machine(run: dict) -> list[str]:
    env = run["environment"]
    libs = ", ".join(f"{k} {v}" for k, v in sorted(env.get("libs", {}).items()) if v)
    load = env.get("loadavg")
    load_end = env.get("loadavg_end")
    lines = [
        "- machine: " + (f"{env['machine']}: " if env.get("machine") else "")
        + f"{env.get('cpu')}, {env.get('logical_cpus')} logical CPUs"
        + (f", {env['memory_gib']} GiB memory" if env.get("memory_gib") else "")
        + (f", GPU {env['gpu']}" if env.get("gpu") else "") + f", {env.get('platform')}, Python {env.get('python')}",
        f"- FastPiPo {env.get('fastpipo_version')} (commit {env.get('git_commit')}"
        + (", working tree dirty" if env.get("git_dirty") else "") + f"); mode `{run['mode']}`, device `{run.get('device')}`",
        f"- libraries: {libs}",
        "- threads: "
        + (f"FastPiPo 1 and {env['fastpipo_threads_default']} ({env.get('available_physical_cores')} physical "
           "cores available), " if env.get("fastpipo_threads_default") else "")
        + f"numba {env.get('numba_threads')}, torch {env.get('torch_threads')}"
        + (f"; load average {load[0]:.1f} at the start, {load_end[0]:.1f} at the end" if load and load_end else ""),
    ]
    inputs = run.get("inputs") or []
    if inputs:
        lines.append("- inputs: " + ", ".join(f"`{i['id']}` ({(i.get('sha256') or '?')[:12]})" for i in inputs))
    for upd in run.get("updates") or ():
        when = datetime.fromtimestamp(upd["started"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        names = ", ".join(f"`{n}`" for n in upd["names"]) or "nothing completed"
        moved = [f"{lib} {v}" for lib, v in sorted((upd.get("libs") or {}).items())
                 if lib != "fastpipo" and v != (env.get("libs") or {}).get(lib)]
        lines.append(f"- rerun: {names} at {when} ("
                     + (f"FastPiPo {upd['fastpipo_version']}, " if upd.get("fastpipo_version") else "")
                     + f"commit {upd.get('git_commit')}"
                     + (", working tree dirty" if upd.get("git_dirty") else "")
                     + "".join(f", {m}" for m in moved) + ")")
    if run.get("skipped"):
        lines.append("- skipped: " + ", ".join(f"`{s['name']}` (missing {', '.join(s['missing'])})" for s in run["skipped"]))
    if run.get("errors"):
        lines.append("- errors: " + ", ".join(f"`{e['name']}`: {e['error']}" for e in run["errors"]))
    return lines


def _conditions(cond: dict) -> list[str]:
    """The load line under a benchmark heading, and a bold warning when the machine was busy."""
    def load(c):
        value = (c or {}).get("loadavg")
        return f"{value[0]:.1f}" if value else "?"

    text = f"Load average {load(cond.get('start'))} → {load(cond.get('end'))}"
    if cond.get("gpu_known") is False:
        text += "; GPU: unknown (no nvidia-smi record or an unmapped device)"
    elif cond.get("gpu") is not None:
        shared = [r for r in cond.get("busy", []) if r.startswith(f"GPU {cond['gpu']} ")]
        first = next((g for g in (cond.get("start") or {}).get("gpus") or () if g["index"] == cond["gpu"]), None)
        idle = first["other_processes"] if first else []
        if shared:
            state = "shared"
        elif idle:
            mib = sum(p.get("used_memory_mib") or 0 for p in idle)
            state = f"idle processes of other programs ({len(idle)}, {mib} MiB)"
        else:
            state = "alone"
        text += f"; GPU {cond['gpu']}: {state}"
    lines = [text + ".", ""]
    if cond.get("busy"):
        lines += [f"**Busy machine: {'; '.join(cond['busy'])}.**", ""]
    return lines


def _benchmark_section(data: dict, smoke: bool) -> list[str]:
    lines = ["", f"### {data['benchmark']} ({data['level'].replace('_', ' ')})", ""]
    if data.get("conditions"):
        lines += _conditions(data["conditions"])
    registered = registry.REGISTRY.get(data["benchmark"])
    notes = registered.notes if registered is not None else data.get("notes")  # notes describe the benchmark
    if notes:
        lines += [notes, ""]
    if smoke:
        lines += ["| case | check |", "| --- | --- |"]
        lines += [f"| {c['name']} | {c['check']} |" for c in data["cases"]]
        return lines
    lines += ["| case | check | variant | median (p95) ms | ratio |", "| --- | --- | --- | ---: | ---: |"]
    for case in data["cases"]:
        stats = case.get("stats") or {}
        if not stats:
            lines.append(f"| {case['name']} | {case['check']} | | | |")
            continue
        pairs = _pairs(case)
        threads = case.get("fastpipo_threads")  # FastPiPo rows at 1 thread and at a second count
        more = case.get("stats_default_threads") or {}
        rows = []
        for variant, s in stats.items():
            if threads and (is_fastpipo(variant) or variant in more):
                rows.append((variant, f"`{variant}` (1 thread)", s))
                if variant in more:
                    n = threads["default"]
                    rows.append((variant, f"`{variant}` ({n} thread{'s' if n != 1 else ''})", more[variant]))
            else:
                rows.append((variant, f"`{variant}`", s))
        for i, (variant, label, s) in enumerate(rows):
            refs = pairs.get(variant, [])
            refs = [refs] if isinstance(refs, str) else refs
            ratio = "; ".join(f"{stats[r]['median_ms'] / s['median_ms']:.1f}× vs `{r}`"
                              for r in refs if r in stats and s["median_ms"] > 0)
            lines.append(f"| {case['name'] if i == 0 else ''} | {case['check'] if i == 0 else ''} | {label} | "
                         f"{_fmt(s)} | {ratio} |")
        if case.get("extra"):
            lines.append(f"| | | extra | `{json.dumps(case['extra'], sort_keys=True)[:300]}` | |")
    return lines


def _registered() -> list[str]:
    lines = ["## Registered benchmarks", "", "| benchmark | level | suites | needs |", "| --- | --- | --- | --- |"]
    for b in sorted(registry.REGISTRY.values(), key=lambda b: b.name):
        lines.append(f"| `{b.name}` | {b.level.replace('_', ' ')} | {', '.join(b.suites)} | {', '.join(b.needs)} |")
    lines += ["", "No timed results are committed: run the commands above on your own machine."]
    return lines


_ROOT = Path(__file__).resolve().parents[2]


def _data_link(out) -> str:
    """The link to benchmarks/DATA.md from the page written at ``out`` (default: benchmarks/results/README.md)."""
    out = (Path(out) if out is not None else _ROOT / "benchmarks" / "results" / "README.md").resolve()
    if not out.is_relative_to(_ROOT.resolve()):  # a page outside the checkout (or on another Windows drive)
        return "https://github.com/panyapat-wongdee/fastpipo/blob/main/benchmarks/DATA.md"
    return os.path.relpath(_ROOT / "benchmarks" / "DATA.md", out.parent).replace(os.sep, "/")


def render_page(run_dirs, out=None) -> str:
    lines = [HEADER.format(data_link=_data_link(out))]
    run_dirs = [Path(d) for d in run_dirs]
    if not run_dirs:
        return "\n".join(lines + _registered()) + "\n"
    for d in run_dirs:
        run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        smoke = run["mode"] == "smoke"
        lines += ["", f"## Run `{d.name}`", ""]
        if smoke:
            lines += ["**Smoke run: every case ran once at the smallest size. It is not a measurement; only the equality "
                      "checks are shown.**", ""]
        lines += _machine(run)
        for entry in sorted(run["benchmarks"], key=lambda b: b["name"]):
            lines += _benchmark_section(json.loads((d / f"{entry['name']}.json").read_text(encoding="utf-8")), smoke)
    return "\n".join(lines) + "\n"


def check(path, run_dirs) -> bool:
    path = Path(path)
    return path.is_file() and path.read_text(encoding="utf-8") == render_page(run_dirs, out=path)


def write(path, run_dirs) -> Path:
    path = Path(path)
    path.write_text(render_page(run_dirs, out=path), encoding="utf-8")
    return path
