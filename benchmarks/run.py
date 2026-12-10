#!/usr/bin/env python
"""The benchmark command line.

    python benchmarks/run.py list [--suite quick|full] [--missing]
    python benchmarks/run.py fetch ID... | --all [--accept-license]
    python benchmarks/run.py run (--suite quick|full | NAME_OR_GLOB...) [--smoke] [--device cuda:0] [--out DIR]
                                                             [--update [--allow-other-commit]]
    python benchmarks/run.py data [--check] [--out PATH]
    python benchmarks/run.py page [RUN_DIR...] [--check] [--out PATH]

See benchmarks/README.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.harness import runner  # noqa: E402


def _cast(text):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def _parse_params(items):
    """``KEY=VALUE`` overrides: numbers stay numbers, ``a,b,c`` becomes a tuple."""
    params = {}
    for item in items or ():
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--param expects KEY=VALUE, got {item!r}")
        params[key] = tuple(_cast(v) for v in value.split(",")) if "," in value else _cast(value)
    return params


def cmd_list(args):
    runner.load_suites()
    rows = runner.select(suite=args.suite)
    shown = 0
    print(f"{'name':44} {'level':12} {'suites':12} needs")
    for bench in rows:
        missing = runner.missing_needs(bench)
        if args.missing and not missing:
            continue
        shown += 1
        flag = f"   [missing: {', '.join(missing)}]" if missing else ""
        print(f"{bench.name:44} {bench.level:12} {','.join(bench.suites):12} {','.join(bench.needs)}{flag}")
    print(f"{shown} benchmark(s)")
    return 0


def cmd_fetch(args):
    from benchmarks.harness import fetch

    return fetch.main(args.ids, all_sources=args.all, accept_license=args.accept_license)


def cmd_data(args):
    from benchmarks.harness import data_md

    runner.load_suites()
    path = Path(args.out) if args.out else ROOT / "benchmarks" / "DATA.md"
    if args.check:
        if data_md.check(path):
            return 0
        print(f"{path} is out of date: run `python benchmarks/run.py data`")
        return 1
    print(f"wrote {data_md.write(path)}")
    return 0


def cmd_page(args):
    from benchmarks.harness import page

    runner.load_suites()
    path = Path(args.out) if args.out else ROOT / "benchmarks" / "results" / "README.md"
    if args.check:
        if page.check(path, args.run_dirs):
            return 0
        print(f"{path} is out of date: run `python benchmarks/run.py page`")
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"wrote {page.write(path, args.run_dirs)}")
    return 0


def cmd_run(args):
    runner.load_suites()
    if args.suite and args.names:
        raise SystemExit("give --suite or benchmark names, not both")
    if not args.suite and not args.names:
        raise SystemExit("give --suite quick|full or at least one benchmark name or glob")
    selected = runner.select(patterns=args.names or None, suite=args.suite)
    mode = "smoke" if args.smoke else (args.suite if args.suite == "quick" else "full")
    if args.allow_other_commit and not args.update:
        raise SystemExit("--allow-other-commit applies to --update only")
    if args.update and not args.out:
        raise SystemExit("--update needs --out: the run directory whose benchmarks are replaced")
    out = Path(args.out) if args.out else runner.default_out_dir(ROOT / "benchmarks" / "results", mode)
    device = args.device or ("cpu" if args.suite == "quick" or not _has_cuda() else "cuda:0")
    code = runner.run_benchmarks(selected, out_dir=out, mode=mode, device=device,
                                 cli_params=_parse_params(args.param), update=args.update,
                                 allow_other_commit=args.allow_other_commit)
    print(f"results: {out}")
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="registered benchmarks, what they need, what is missing here")
    p.add_argument("--suite", choices=("quick", "full"))
    p.add_argument("--missing", action="store_true", help="only benchmarks with a missing need")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("fetch", help="download inputs from the catalogue (shows each license first)")
    p.add_argument("ids", nargs="*", metavar="ID")
    p.add_argument("--all", action="store_true", help="every downloadable input")
    p.add_argument("--accept-license", action="store_true", help="accept the licenses and terms shown, without asking")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("data", help="write benchmarks/DATA.md from the catalogue")
    p.add_argument("--check", action="store_true", help="exit 1 when the file is out of date")
    p.add_argument("--out", help="path (default: benchmarks/DATA.md)")
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("page", help="render the results page from run directories (none: list the benchmarks)")
    p.add_argument("run_dirs", nargs="*", metavar="RUN_DIR")
    p.add_argument("--check", action="store_true", help="exit 1 when the file is out of date")
    p.add_argument("--out", help="path (default: benchmarks/results/README.md)")
    p.set_defaults(func=cmd_page)

    p = sub.add_parser("run", help="run a suite or the named benchmarks")
    p.add_argument("names", nargs="*", metavar="NAME_OR_GLOB")
    p.add_argument("--suite", choices=("quick", "full"))
    p.add_argument("--smoke", action="store_true", help="every case once at the smallest size; not a measurement")
    p.add_argument("--device", default=None, help="default: cuda:0 when there is a GPU, else cpu; the quick suite uses cpu")
    p.add_argument("--out", help="run directory (default: benchmarks/results/<timestamp>-<host>-<mode>)")
    p.add_argument("--param", action="append", metavar="KEY=VALUE", help="override a benchmark parameter")
    p.add_argument("--update", action="store_true",
                   help="rerun the selected benchmarks into the existing run directory --out, replacing their results")
    p.add_argument("--allow-other-commit", action="store_true",
                   help="with --update: allow a commit or working tree other than the one the run measured")
    p.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


def _has_cuda():
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    sys.exit(main())
