"""Checks the built distributions: licenses are shipped and the wheel holds only the package.

    python tools/check_dist.py dist/*.whl dist/*.tar.gz

Exit status 1 and a message per problem when a check fails. Prints the file list of every archive.
"""
import re
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

REQUIRED_LICENSES = ("LICENSE", "LICENSES/nanobind.txt", "LICENSES/robin-map.txt",
                     "LICENSES/supervision.txt", "LICENSES/ensemble-boxes.txt")
WHEEL_REQUIRED = ("fastpipo/py.typed", "fastpipo/_core.pyi")  # the package is typed and ships the extension stub
SDIST_REQUIRED = ("python/fastpipo/py.typed",)
WHEEL_FORBIDDEN_PREFIXES = ("tests/", "benchmarks/", "docs/", "specs/", ".github/", "AGENTS.md", "CLAUDE.md")
# Agent instructions and specs stay in the repository: neither archive ships them.
SDIST_FORBIDDEN_PREFIXES = ("specs/", ".github/", "AGENTS.md", "CLAUDE.md")
# The C++ install rules (headers, static library, CMake package) belong to the CMake build, never to a wheel.
WHEEL_FORBIDDEN_SUFFIXES = (".a", ".lib", ".hpp")
WHEEL_FORBIDDEN_DIRS = ("include", "lib/cmake")


def names_of(path):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            return z.namelist()
    with tarfile.open(path) as t:
        # drop the leading "<name>-<version>/" directory of an sdist
        return [n.split("/", 1)[1] for n in t.getnames() if "/" in n]


def read_member(path, wanted):
    """Text of the archive member `wanted` (relative to the sdist root), or None."""
    with tarfile.open(path) as t:
        for member in t.getmembers():
            if member.name.split("/", 1)[-1] == wanted and member.isfile():
                return t.extractfile(member).read().decode("utf-8")
    return None


def cmake_version(text):
    m = re.search(r"^\s*project\(\s*fastpipo\s+VERSION\s+([0-9][0-9A-Za-z.]*)", text, re.MULTILINE)
    return m.group(1) if m else None


def version_problems(path):
    """CMakeLists.txt `project(fastpipo VERSION x)` must equal the pyproject.toml version."""
    if path.suffix == ".whl":
        cmake_text = (REPO / "CMakeLists.txt").read_text(encoding="utf-8")
        pyproject_text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    else:
        cmake_text = read_member(path, "CMakeLists.txt")
        pyproject_text = read_member(path, "pyproject.toml")
        if cmake_text is None or pyproject_text is None:
            return [f"{path.name}: CMakeLists.txt or pyproject.toml is missing from the sdist"]
    wanted = tomllib.loads(pyproject_text)["project"]["version"]
    found = cmake_version(cmake_text)
    if found != wanted:
        return [f"{path.name}: CMakeLists.txt says version {found}, pyproject.toml says {wanted}"]
    return []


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
        problems.extend(version_problems(path))
        if path.suffix == ".whl":
            for n in names:
                if n.startswith(WHEEL_FORBIDDEN_PREFIXES):
                    problems.append(f"{path.name}: unexpected file {n}")
                if n.endswith(WHEEL_FORBIDDEN_SUFFIXES) or any(
                    f"/{d}/" in f"/{n}" for d in WHEEL_FORBIDDEN_DIRS
                ):
                    problems.append(f"{path.name}: C++ install file in a wheel: {n}")
        else:
            problems.extend(f"{path.name}: unexpected file {n}" for n in names if n.startswith(SDIST_FORBIDDEN_PREFIXES))
    for p in problems:
        print("ERROR:", p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: check_dist.py DIST [DIST ...]")
    sys.exit(main(sys.argv[1:]))
