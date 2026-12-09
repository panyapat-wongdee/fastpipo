"""Select benchmarks, run them with the timing protocol, and write the run directory."""

from __future__ import annotations

import fnmatch
import gc
import importlib
import pkgutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from . import inputs
from .registry import REGISTRY, Benchmark, Context
from .report import env_info, loadavg, write_json
from .timing import cuda_sync, interleaved, summarize

FETCH_HINT = "python benchmarks/run.py fetch {ids} --accept-license"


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
    import hashlib
    import socket

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    host = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:8]
    return root / f"{stamp}-{host}-{mode}"


def _input_record(source_id: str) -> dict:
    marker = inputs.cache_dir() / source_id / ".ok"
    try:
        sha = marker.read_text().strip()
    except OSError:
        sha = None
    return {"id": source_id, "sha256": sha}


def _run_one(bench: Benchmark, ctx: Context, mode: str, out_dir: Path) -> tuple[bool, dict]:
    """Run every case of ``bench``. Returns (ok, summary)."""
    ok = True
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
            samples = interleaved(case.variants, warmup, repeats, setups=case.setups or None,
                                  sync_names=case.sync_names, sync=cuda_sync if case.sync_names else None)
            entry["stats"] = {variant: summarize(s) for variant, s in samples.items()}
        if case.extra:
            entry["extra"] = case.extra()
        cases_out.append(entry)
        case = None  # a big case (object lists, captured arrays) must not slow the collector for the next one
        gc.collect()
    write_json({"benchmark": bench.name, "level": bench.level, "notes": bench.notes, "mode": mode,
                "config": ctx.params, "cases": cases_out}, out_dir / f"{bench.name}.json")
    return ok, {"name": bench.name, "level": bench.level, "cases": len(cases_out), "ok": ok}


def run_benchmarks(selected, *, out_dir, mode, device, cli_params) -> int:
    """Run ``selected`` and write ``out_dir/run.json`` and one JSON per benchmark. Returns the exit code (1 on a
    reference mismatch or an error, 0 otherwise; a skipped benchmark is not an error)."""
    out_dir = Path(out_dir)
    check_cli_params(selected, cli_params)
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; choose another --out")
    try:
        out_dir.mkdir(parents=True)
    except FileExistsError:  # another run made it between the check and here
        raise SystemExit(f"{out_dir} exists; choose another --out") from None
    inputs.DEVICE = device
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
        ctx = Context(params=params, device=device, smoke=(mode == "smoke"), data=inputs.path)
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
    env = env_info()
    env["loadavg_end"] = loadavg()
    write_json({"mode": mode, "device": device, "cli_params": cli_params, "environment": env,
                "started": started, "finished": time.time(), "benchmarks": ran, "skipped": skipped,
                "errors": errors, "inputs": [_input_record(i) for i in used]}, out_dir / "run.json")
    return code
