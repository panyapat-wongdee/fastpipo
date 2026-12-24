"""Select benchmarks, run them with the timing protocol, and write the run directory."""

from __future__ import annotations

import fnmatch
import gc
import importlib
import json
import os
import pkgutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from . import inputs
from .registry import REGISTRY, Benchmark, Context
from . import report
from .report import env_info, loadavg, write_json
from .timing import cuda_sync, interleaved, summarize

FETCH_HINT = "python benchmarks/run.py fetch {ids} --accept-license"

QUIET_LOADAVG = 4.0
"""A benchmark is published only when the 1-minute load average stayed at or below this at its start and its end
(chosen on a machine with 64 logical CPUs whose quiet runs were at about 2)."""

QUIET_GPU_UTIL = 10
"""Other programs may keep idle processes on a shared GPU (memory held, no compute). The GPU counts as shared when
such a process computes (utilization above this percentage at the start, before the benchmark launches any work)
or when a process that was not there at the start appears by the end."""


def load_suites():
    """Import every module of ``benchmarks.suites`` so its benchmarks register."""
    pkg = importlib.import_module("benchmarks.suites")
    for info in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"benchmarks.suites.{info.name}")
    return REGISTRY


def select(patterns=None, suite=None) -> list[Benchmark]:
    """Registered benchmarks sorted by name, filtered by suite and by name globs (each glob must match something)."""
    chosen = [b for b in REGISTRY.values() if suite is None or suite in b.suites]
    if patterns:
        matched = []
        for pat in patterns:
            hit = [b for b in REGISTRY.values() if fnmatch.fnmatchcase(b.name, pat)]
            if not hit:
                raise SystemExit(f"nothing registered matches {pat!r}; see `python benchmarks/run.py list`")
            matched.extend(b for b in hit if b not in matched)
        chosen = matched
    return sorted(chosen, key=lambda b: b.name)


def _gpu_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def missing_needs(bench: Benchmark) -> list[str]:
    """The needs of ``bench`` this machine lacks: ``gpu`` without CUDA, catalogue ids that are not fetched."""
    missing = []
    for need in bench.needs:
        if need == "cpu":
            continue
        if need == "gpu":
            if not _gpu_available():
                missing.append("gpu")
        elif not inputs.available(need):
            missing.append(need)
    return missing


def effective_params(bench: Benchmark, mode: str, cli_params: dict) -> dict:
    params = dict(bench.params)
    if mode == "quick":
        params.update(bench.quick_params)
    elif mode == "smoke":
        params.update(bench.smoke_params)
        params.update(repeats=1, warmup=0)
    for key, value in cli_params.items():  # `--param sizes=1000` overrides a list with a list of one
        if isinstance(params.get(key), (tuple, list)) and not isinstance(value, (tuple, list)):
            value = (value,)
        params[key] = value
    return params


def check_cli_params(selected, cli_params) -> None:
    """Every ``--param`` key must be a parameter of at least one selected benchmark (a typo would be ignored silently)."""
    known = {k for b in selected for d in (b.params, b.quick_params, b.smoke_params) for k in d}
    for key in cli_params:
        if key not in known:
            raise SystemExit(f"unknown parameter {key!r}; the selected benchmarks take: {', '.join(sorted(known)) or 'none'}")


def default_out_dir(root: Path, mode: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return root / f"{stamp}-{mode}"


def _input_record(source_id: str) -> dict:
    marker = inputs.cache_dir() / source_id / ".ok"
    try:
        sha = marker.read_text().strip()
    except OSError:
        sha = None
    return {"id": source_id, "sha256": sha}


def gpu_index(device: str) -> int | None:
    """The ``nvidia-smi`` index of the GPU ``device`` runs on (``CUDA_VISIBLE_DEVICES`` maps ``cuda:k`` to its k-th
    entry), or None for a CPU device or a mapping by UUID that cannot be resolved here."""
    if not device.startswith("cuda"):
        return None
    _, _, k = device.partition(":")
    k = int(k) if k.isdigit() else 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not visible.strip():
        return k
    entries = [e.strip() for e in visible.split(",")]
    if k >= len(entries) or not entries[k].isdigit():
        return None
    return int(entries[k])


def _gpu_known(device: str, start: dict) -> bool:
    """False for a GPU benchmark whose GPU cannot be identified (UUIDs in CUDA_VISIBLE_DEVICES) or observed (no
    nvidia-smi): its quiet record then means nothing."""
    if not device.startswith("cuda"):
        return True
    return gpu_index(device) is not None and start.get("gpus") is not None


def busy(start: dict, end: dict, device: str) -> list[str]:
    """Why the machine was not quiet during one benchmark (empty when it was): a 1-minute load average above
    ``QUIET_LOADAVG`` at its start or end; on the GPU it used, another program's process with utilization above
    ``QUIET_GPU_UTIL`` at the start, or a process of another program that appeared during the benchmark. A CPU
    benchmark checks load only."""
    reasons = []
    for when, cond in (("start", start), ("end", end)):
        load = cond.get("loadavg")
        if load and load[0] > QUIET_LOADAVG:
            reasons.append(f"load average {load[0]:.2f} > {QUIET_LOADAVG} at the {when}")
    index = gpu_index(device)
    if index is None:
        return reasons

    def gpu(cond):
        return next((g for g in cond.get("gpus") or () if g["index"] == index), None)

    first, last = gpu(start), gpu(end)
    if first and first["other_processes"] and (first["utilization"] or 0) > QUIET_GPU_UTIL:
        reasons.append(f"GPU {index} {first['utilization']}% busy with other processes "
                       f"({len(first['other_processes'])}) at the start")
    if last:
        before = {p["pid"] for p in first["other_processes"]} if first else set()
        new = [p for p in last["other_processes"] if p["pid"] not in before]
        if new:
            procs = ", ".join(f"{p['used_memory_mib']} MiB" for p in new)
            reasons.append(f"GPU {index} shared with processes that started during the benchmark: {len(new)} ({procs})")
    return reasons


def _without_pids(cond: dict) -> dict:
    """``cond`` as the run directory stores it. Process ids only tell a new process from an old one while the benchmark
    runs; a published file counts the other processes and their memory."""
    gpus = cond.get("gpus")
    if gpus is None:
        return cond
    return {**cond, "gpus": [{**g, "other_processes": [{"used_memory_mib": p["used_memory_mib"]}
                                                       for p in g["other_processes"]]} for g in gpus]}


SETTLE_SECONDS = 2.0
"""nvidia-smi reports utilization over its last sample period: after the previous benchmark's GPU work is synchronized,
wait this long so the start sample does not see FastPiPo's own work."""


def _settle(device: str) -> None:
    if not device.startswith("cuda"):
        return
    try:
        cuda_sync()
    except Exception:  # noqa: BLE001  (no torch: nothing of ours runs on the GPU)
        return
    time.sleep(SETTLE_SECONDS)


def _fastpipo():
    import fastpipo

    return fastpipo


def _time_case(case, warmup: int, repeats: int, default_threads: int) -> dict:
    """Every variant with FastPiPo at 1 thread (``stats``, the rows earlier runs have) and every FastPiPo variant again at
    the run's second thread count (``stats_default_threads``) when that is above 1 (v0.21), all in one interleaved
    rotation, so load drift on a shared machine reaches every row alike; the two counts of a variant run back to back,
    their order swapped every repeat, so both follow the same calls (a slow reference just before a short call leaves
    caches and threads behind that change its time). The thread count is set in the untimed setup
    of each call. References do not use FastPiPo's threads, so they are timed once."""
    fpp = _fastpipo()
    before = fpp.get_num_threads()
    # FastPiPo variants: the names the page recognizes and every key of `pairs` (a variant with a reference).
    ours = [n for n in case.variants if page_is_fastpipo(n) or n in (case.pairs or {})] if default_threads > 1 else []
    default_key = "{}\x00default"
    variants, setups, sync_names = {}, {}, []

    def with_threads(n, setup):
        def run_setup():
            fpp.set_num_threads(n)
            return setup() if setup is not None else ()

        return run_setup

    for name, fn in case.variants.items():
        variants[name] = fn
        setups[name] = with_threads(1, (case.setups or {}).get(name))
        if name in case.sync_names:
            sync_names.append(name)
    for name in ours:
        key = default_key.format(name)
        variants[key] = case.variants[name]
        setups[key] = with_threads(default_threads, (case.setups or {}).get(name))
        if name in case.sync_names:
            sync_names.append(key)
    try:
        samples = interleaved(variants, warmup, repeats, setups=setups, sync_names=tuple(sync_names),
                              sync=cuda_sync if sync_names else None,
                              twins={n: default_key.format(n) for n in ours})
    finally:
        fpp.set_num_threads(before)
    out = {"stats": {n: summarize(samples[n]) for n in case.variants}, "fastpipo_threads": {"default": default_threads}}
    if ours:
        out["stats_default_threads"] = {n: summarize(samples[default_key.format(n)]) for n in ours}
    return out


def page_is_fastpipo(name: str) -> bool:
    from .page import is_fastpipo

    return is_fastpipo(name)


def _run_one(bench: Benchmark, ctx: Context, mode: str, out_dir: Path) -> tuple[bool, dict]:
    """Run every case of ``bench``. Returns (ok, summary)."""
    ok = True
    _settle(ctx.device)
    start = report.conditions()
    cases_out = []
    for case in bench.fn(ctx):
        warmup = int(case.warmup if case.warmup is not None else ctx.params.get("warmup", 2))
        repeats = int(case.repeats if case.repeats is not None else ctx.params.get("repeats", 11))
        if ctx.smoke:  # a smoke run is every case once, whatever a case asks for
            warmup, repeats = 0, 1
        entry = {"name": case.name, "config": case.config, "repeats": repeats, "warmup": warmup}
        if case.pairs:
            entry["pairs"] = dict(case.pairs)
        try:
            entry["check"] = case.check() if case.check else "unchecked"
        except AssertionError as exc:
            ok = False
            entry["check"] = f"mismatch: {exc}"
            print(f"MISMATCH {bench.name} / {case.name}: {exc}")
            cases_out.append(entry)
            case = None
            gc.collect()
            continue
        if case.variants:  # a case with no variants records only its check (a skipped reference)
            entry.update(_time_case(case, warmup, repeats, ctx.threads))
        if case.extra:
            entry["extra"] = case.extra()
        cases_out.append(entry)
        case = None  # a big case (object lists, captured arrays) must not slow the collector for the next one
        gc.collect()
    end = report.conditions()
    reasons = busy(start, end, ctx.device)
    if reasons:
        print(f"BUSY {bench.name}: {'; '.join(reasons)} (rerun it with --update when the machine is quiet)")
    write_json({"benchmark": bench.name, "level": bench.level, "notes": bench.notes, "mode": mode,
                "config": ctx.params, "cases": cases_out,
                "conditions": {"start": _without_pids(start), "end": _without_pids(end), "gpu": gpu_index(ctx.device),
                               "gpu_known": _gpu_known(ctx.device, start), "busy": reasons}},
               out_dir / f"{bench.name}.json")
    return ok, {"name": bench.name, "level": bench.level, "cases": len(cases_out), "ok": ok}


def _open_update(out_dir: Path, mode: str, allow_other_commit: bool) -> dict:
    """The run.json an update goes into; refused when this tree is not the measured commit (unless allowed)."""
    path = out_dir / "run.json"
    if not path.is_file():
        raise SystemExit(f"--update needs an existing run: {path} not found")
    run = json.loads(path.read_text(encoding="utf-8"))
    if run.get("mode") != mode:
        raise SystemExit(f"{out_dir} is a {run.get('mode')!r} run; an update in mode {mode!r} would mix them")
    measured = run["environment"].get("git_commit")
    here = report._git("rev-parse", "--short", "HEAD")
    dirty = bool(report._git("status", "--porcelain"))
    if not allow_other_commit and (here != measured or dirty):
        what = f"commit {here}" + (" with a dirty working tree" if dirty else "")
        raise SystemExit(f"{out_dir} measured commit {measured}; this is {what}. Rerun from that commit, or pass "
                         "--allow-other-commit (the update record names the commit)")
    env = env_info()
    for key in ("cpu", "logical_cpus", "gpu"):  # times of two machines never share a run
        if env.get(key) != run["environment"].get(key):
            raise SystemExit(f"{out_dir} was measured on {key} {run['environment'].get(key)!r}; this machine has "
                             f"{env.get(key)!r}. Rerun everything here into another --out")
    return run


def run_benchmarks(selected, *, out_dir, mode, device, cli_params, update: bool = False,
                   allow_other_commit: bool = False) -> int:
    """Run ``selected`` and write ``out_dir/run.json`` and one JSON per benchmark. Returns the exit code (1 on a
    reference mismatch or an error, 0 otherwise; a skipped benchmark is not an error).

    With ``update`` the run directory must exist: the selected benchmarks' JSON files and run.json entries are
    replaced (an error or a skip leaves the earlier record) and run.json gains an ``updates`` entry. An update that
    only adds benchmarks the run lacks, from the same clean commit, continues the run instead (a long run made in
    parts): no ``updates`` entry. A machine with another CPU or GPU is refused."""
    out_dir = Path(out_dir)
    check_cli_params(selected, cli_params)
    previous = None
    if update:
        previous = _open_update(out_dir, mode, allow_other_commit)
    else:
        if out_dir.exists():
            raise SystemExit(f"{out_dir} exists; choose another --out (or --update to rerun benchmarks into it)")
        try:
            out_dir.mkdir(parents=True)
        except FileExistsError:  # another run made it between the check and here
            raise SystemExit(f"{out_dir} exists; choose another --out") from None
    inputs.DEVICE = device
    fpp = _fastpipo()
    found_threads = fpp.get_num_threads()  # FASTPIPO_NUM_THREADS, an explicit setting, or the default (1)
    # The second count of every FastPiPo variant: the count in force when it is above 1, otherwise the physical cores
    # available at most 8 (FastPiPo's default is 1 since 0.21.0; the run still measures what threads change).
    default_threads = found_threads if found_threads > 1 else min(int(fpp._core.available_physical_cores()), 8)
    code = 0
    ran, skipped, errors, used = [], [], [], []
    started = time.time()
    for bench in selected:
        missing = missing_needs(bench)
        if missing:
            catalogue_ids = inputs.fetch_targets([m for m in missing if m != "gpu"])
            print(f"skip {bench.name}: missing {', '.join(missing)}")
            if catalogue_ids:
                print("  " + FETCH_HINT.format(ids=" ".join(catalogue_ids)))
            skipped.append({"name": bench.name, "missing": missing})
            continue
        params = effective_params(bench, mode, cli_params)
        ctx = Context(params=params, device=device, smoke=(mode == "smoke"), data=inputs.path,
                      threads=default_threads)
        print(f"run  {bench.name} ({bench.level}, {mode})")
        try:
            ok, summary = _run_one(bench, ctx, mode, out_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR {bench.name}: {type(exc).__name__}: {exc}")
            errors.append({"name": bench.name, "error": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc()})
            code = 1
            continue
        ran.append(summary)
        used.extend(n for n in bench.needs if n not in ("cpu", "gpu") and n not in used)
        if not ok:
            code = 1
    fpp.set_num_threads(found_threads)  # leave the count as the run found it
    env = env_info()
    env["loadavg_end"] = loadavg()
    env["fastpipo_threads_default"] = default_threads
    env["available_physical_cores"] = int(fpp._core.available_physical_cores())
    if previous is None:
        write_json({"mode": mode, "device": device, "cli_params": cli_params, "environment": env,
                    "started": started, "finished": time.time(), "benchmarks": ran, "skipped": skipped,
                    "errors": errors, "inputs": [_input_record(i) for i in used]}, out_dir / "run.json")
        return code
    done = {b["name"] for b in ran}
    reruns = done & {b["name"] for b in previous["benchmarks"]}
    continues = not reruns and not env["git_dirty"] and env["git_commit"] == previous["environment"].get("git_commit")
    for key in ("benchmarks", "skipped", "errors"):
        previous[key] = [e for e in previous.get(key, []) if e["name"] not in done]
    previous["benchmarks"] = sorted(previous["benchmarks"] + ran, key=lambda b: b["name"])
    known = {i["id"] for i in previous.get("inputs", [])}
    previous.setdefault("inputs", []).extend(_input_record(i) for i in used if i not in known)
    if continues:
        now = {e["name"] for e in skipped + errors}
        for key, new in (("skipped", skipped), ("errors", errors)):
            previous[key] = [e for e in previous[key] if e["name"] not in now] + new
        previous["finished"] = time.time()
        previous["environment"]["loadavg_end"] = env["loadavg_end"]
        write_json(previous, out_dir / "run.json")
        return code
    previous.setdefault("updates", []).append({
        "names": sorted(done), "skipped": skipped, "errors": errors, "device": device, "cli_params": cli_params,
        "started": started, "finished": time.time(), "git_commit": env["git_commit"], "git_dirty": env["git_dirty"],
        "fastpipo_version": env["fastpipo_version"], "loadavg_end": env["loadavg_end"],
        "python": env["python"], "libs": env["libs"]})
    write_json(previous, out_dir / "run.json")
    return code
