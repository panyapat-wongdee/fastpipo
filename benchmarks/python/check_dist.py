"""Checks the built distributions: licenses are shipped and the wheel holds only the package.

    python benchmarks/python/check_dist.py dist/*.whl dist/*.tar.gz

Exit status 1 and a message per problem when a check fails. Prints the file list of every archive.
"""
import sys
import tarfile
import zipfile
from pathlib import Path

REQUIRED_LICENSES = ("LICENSE", "LICENSES/nanobind.txt", "LICENSES/robin-map.txt",
                     "LICENSES/supervision.txt", "LICENSES/ensemble-boxes.txt")
WHEEL_REQUIRED = ("fastpipo/py.typed", "fastpipo/_core.pyi")  # the package is typed and ships the extension stub
SDIST_REQUIRED = ("python/fastpipo/py.typed",)
WHEEL_FORBIDDEN_PREFIXES = ("tests/", "benchmarks/", "docs/", ".kiro/", ".github/")


def names_of(path):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            return z.namelist()
    with tarfile.open(path) as t:
        # drop the leading "<name>-<version>/" directory of an sdist
        return [n.split("/", 1)[1] for n in t.getnames() if "/" in n]


def has(names, wanted):
    return any(n == wanted or n.endswith("/" + wanted) for n in names)


def main(paths):
    problems = []
    for raw in paths:
        path = Path(raw)
        names = names_of(path)
        print(f"== {path.name}: {len(names)} files")
        for n in sorted(names):
            print("  ", n)
        for lic in REQUIRED_LICENSES:
            if not has(names, lic):
                problems.append(f"{path.name}: missing {lic}")
        for wanted in WHEEL_REQUIRED if path.suffix == ".whl" else SDIST_REQUIRED:
            if not has(names, wanted):
                problems.append(f"{path.name}: missing {wanted}")
        if path.suffix == ".whl":
            for n in names:
                if n.startswith(WHEEL_FORBIDDEN_PREFIXES):
                    problems.append(f"{path.name}: unexpected file {n}")
    for p in problems:
        print("ERROR:", p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: check_dist.py DIST [DIST ...]")
    sys.exit(main(sys.argv[1:]))
