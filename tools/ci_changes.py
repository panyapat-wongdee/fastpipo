"""What a push or pull request touches, for the `changes` job of `.github/workflows/ci.yml`.

Prints `code=true|false` and `native=true|false` (appended to `$GITHUB_OUTPUT` when that is set):

- `code`: some file outside the documentation set changed. When false, CI runs only the documentation site and the
  Python 3.12 / NumPy 2.x test leg (which also checks the Markdown that tests read: AGENTS.md, the benchmark page, the
  API pages, the version strings).
- `native`: the C++ core, the build or the wheel contents changed: the sanitizer and wheel jobs run only then.

Every case it cannot decide (a manual or scheduled run, the first push of a branch, a base commit that is not in the
clone, a failing `git diff`) counts as everything changed.

Usage: python tools/ci_changes.py --event EVENT [--base SHA] [--head SHA]
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import subprocess
import sys

# Files whose change cannot alter a build or a test result outside the Python 3.12 / NumPy 2.x leg.
DOCS_ONLY = (
    "*.md",
    "docs/*",
    "specs/*",
    "mkdocs.yml",
    "requirements-docs.txt",
    "CITATION.cff",
    ".github/ISSUE_TEMPLATE/*",
    ".github/dependabot.yml",
    ".git-blame-ignore-revs",
)

# Files that the C++ build, the sanitizer jobs or the wheels depend on.
NATIVE = (
    "src/*",
    "include/*",
    "CMakeLists.txt",
    "cmake/*",
    "tests/cpp/*",
    "tests/cmake/*",
    "pyproject.toml",
    "requirements-build.txt",
    "LICENSE",
    "LICENSES/*",
    "tools/check_dist.py",
    ".clang-tidy",
    ".github/workflows/ci.yml",
)

_ZERO = "0" * 40


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(path, p) for p in patterns)


def classify(files: list[str] | None) -> dict[str, bool]:
    """`{"code": ..., "native": ...}` for the changed paths; ``None`` (unknown) counts as everything changed."""
    if files is None:
        return {"code": True, "native": True}
    return {
        "code": any(not _matches(f, DOCS_ONLY) for f in files),
        "native": any(_matches(f, NATIVE) for f in files),
    }


def changed_files(event: str, base: str, head: str) -> list[str] | None:
    """The paths changed between ``base`` and ``head``, or ``None`` when that cannot be known."""
    if event not in ("push", "pull_request") or not base or base == _ZERO:
        return None
    try:
        out = subprocess.run(["git", "diff", "--name-only", base, head], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line for line in out.stdout.splitlines() if line]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--event", required=True)
    parser.add_argument("--base", default="")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args(argv)
    files = changed_files(args.event, args.base, args.head)
    result = classify(files)
    print(f"changed files: {'unknown' if files is None else len(files)}")
    for path in (files or [])[:50]:
        print(f"  {path}")
    lines = [f"{key}={str(value).lower()}" for key, value in result.items()]
    print("\n".join(lines))
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
