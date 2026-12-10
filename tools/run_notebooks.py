#!/usr/bin/env python
"""Execute the example notebooks (docs/examples/*.ipynb) with nbclient, as CI does.

    python tools/run_notebooks.py [--write] [--timeout 900] [NAME...]

Each notebook runs in ``docs/examples/`` with the ``python3`` kernel. Without ``--write`` the executed copy is
discarded (CI checks only that every cell runs); with ``--write`` the outputs are saved in place. Exits 1 when a cell
fails, naming the notebook and the cell.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples"


def run_one(path: Path, timeout: int, write: bool) -> bool:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(EXAMPLES)}})
    start = time.perf_counter()
    try:
        client.execute()
    except CellExecutionError as exc:
        index = next((i for i, c in enumerate(nb.cells) if any(o.get("output_type") == "error"
                                                              for o in c.get("outputs", []))), None)
        print(f"FAIL {path.name} (cell {index}):\n{exc}")
        return False
    print(f"ok   {path.name} ({time.perf_counter() - start:.0f} s)")
    if write:
        for cell in nb.cells:  # wall-clock metadata would change on every run
            cell.get("metadata", {}).pop("execution", None)
        nbformat.write(nb, path)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="NAME", help="notebook names without .ipynb (default: all)")
    parser.add_argument("--write", action="store_true", help="save the outputs into the notebooks")
    parser.add_argument("--timeout", type=int, default=900, help="seconds per cell (default 900)")
    args = parser.parse_args(argv)
    if args.names:
        paths = [EXAMPLES / f"{n.removesuffix('.ipynb')}.ipynb" for n in args.names]
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            print(f"no such notebook: {', '.join(missing)}")
            return 1
    else:
        paths = sorted(EXAMPLES.glob("*.ipynb"))
    if not paths:
        print(f"no notebooks in {EXAMPLES}")
        return 1
    failed = [p.name for p in paths if not run_one(p, args.timeout, args.write)]
    if failed:
        print(f"{len(failed)} of {len(paths)} notebooks failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
