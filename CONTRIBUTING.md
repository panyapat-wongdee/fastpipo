# Contributing to FastPiPo

Thanks for your interest. FastPiPo is small and early (0.x), so issues are the best place to start:
please open one before a large pull request, so we can agree on the approach first. Questions and ideas are welcome
in [Discussions](https://github.com/panyapat-wongdee/fastpipo/discussions). Everyone taking part follows the
[code of conduct](CODE_OF_CONDUCT.md).

## Reporting a problem

- **Results differ from a reference library** (SAHI, supervision, ensemble-boxes, torchvision, Ultralytics, transformers, mmpose or rtmlib): use the "Result mismatch" issue form.
  Include the library versions, the function and arguments, and the smallest input that shows the difference
  (an `.npz` file or a few rows of boxes, scores and class ids). Exact compatibility is a core goal,
  so these reports are especially useful.
- **Other bugs**: use the "Bug report" form.
- **Security issues**: do not open a public issue; see [SECURITY.md](SECURITY.md).

## Development setup

Needs a C++17 compiler, CMake 3.26 or newer, and Python 3.11 or newer.

```bash
pip install -r requirements-build.txt numpy
pip install --no-build-isolation -e .
pip install -r requirements-test.txt
```

## Tests

```bash
pytest tests/python -q -n auto -m "not wallclock"   # full suite on every core (pytest-xdist), about 7 minutes with 4 workers
pytest tests/python -q -m wallclock                  # the wall-clock guards, serially (a busy machine fails them)
pytest tests/python -q --ignore=tests/python/golden   # fast tests, no SAHI or supervision needed
cmake -S . -B build -DFASTPIPO_BUILD_TESTS=ON -DFASTPIPO_BUILD_PYTHON=OFF
cmake --build build && ctest --test-dir build
```

Line coverage of the Python package: `pip install -r requirements-cov.txt`, then
`pytest tests/python --cov --cov-report=term`. CI reports it from the Python 3.12, NumPy 2.x `test` job as the artifact
`coverage-py3.12-numpy2` (`coverage.xml`); there is no coverage gate.

The Python tests include golden tests against SAHI 0.18.0, 0.15.0 and 0.14.1 (both backends), supervision 0.34.2 and 0.32.3,
ensemble-boxes 1.0.11, torch and torchvision, Ultralytics, transformers, mmpose 1.3.2 and rtmlib 0.0.16 (the pins are in
the `requirements-*.txt` files), a test that checks every SAHI code path is exercised, and hypothesis property tests. The C++ tests
use Catch2 and also run under AddressSanitizer and UndefinedBehaviorSanitizer in CI.

A change to merge behavior needs a test that pins it: a hand-checked case in `tests/python`, and a
golden test against the reference library when the behavior comes from one.
`docs/semantics.md` is the specification of what is reproduced; update it with the code.

## Checks

The `lint` job in CI runs three checks with the versions pinned in `requirements-lint.txt`:

```bash
pip install -r requirements-lint.txt
git ls-files 'include/*.hpp' 'src/*.cpp' 'src/*.hpp' 'tests/cpp/*.cpp' 'tests/cpp/*.hpp' | xargs clang-format -i   # layout
cmake -S . -B build-tidy -DCMAKE_EXPORT_COMPILE_COMMANDS=ON && git ls-files 'src/core/*.cpp' 'src/bindings/*.cpp' | xargs -n1 clang-tidy -p build-tidy   # .clang-tidy
cmake --build build-tidy --target _core_stub && cp build-tidy/_core.pyi python/fastpipo/ && python -m mypy   # Python types
```

mypy needs the extension's stub, which the build generates (`python/fastpipo/_core.pyi` is ignored by git); without
it, `_core` is typed as `Any` and calls into it are not checked.

Never change arithmetic or evaluation order to silence a clang-tidy finding: the results are bit-exact
against the references. Suppress it with a `NOLINT(<check>)` comment that gives the reason.
`.git-blame-ignore-revs` lists the formatting commits; `git config blame.ignoreRevsFile .git-blame-ignore-revs`
makes `git blame` skip them.

## Pull requests

- Keep each pull request to one change, with a short description of why.
- CI must pass (Python tests on Linux x86_64 with Python 3.11 to 3.15 and NumPy 1.26 and 2.x, on arm64, Windows and
  macOS, the golden tests with the model runtimes on CPU and on the previous reference releases, C++ tests under
  AddressSanitizer with UndefinedBehaviorSanitizer and under ThreadSanitizer, lint, the documentation site and the
  package check).
- Format C++ with the repository's `.clang-format`.
- Add a line to the unreleased section of `CHANGELOG.md` for user-visible changes.
- Performance claims need numbers from the benchmark suite (`python benchmarks/run.py`, see `benchmarks/README.md`: it lists, fetches the inputs, runs and renders), with the machine stated. A new benchmark is one function in the file of its feature under `benchmarks/suites/`; run `python benchmarks/run.py run <name> --smoke` to check it and regenerate `benchmarks/DATA.md` and `benchmarks/results/README.md` (`run.py data`, `run.py page`).

## API stability

FastPiPo is at 0.x, so the API may still change, but not without notice:

- The public API is every name in `fastpipo.__all__` and the adapter modules `fastpipo.sahi`, `fastpipo.supervision`
  and `fastpipo.ensemble_boxes` (each keeps the API of its reference library). Modules and names that start with an
  underscore, including `fastpipo._core`, are private and may change in any release.
- A patch release (0.Y.Z) only fixes bugs. A minor release (0.Y.0) may add, change or remove public API.
- Before a public function, class, argument or default is removed, renamed or changes its result, it keeps working for
  at least one minor release and emits a `FutureWarning` that names the replacement; the CHANGELOG lists it under
  "Deprecated". A result that differs from the reference library is a bug: it is fixed in the next release without a
  deprecation period and listed under "Fixed".
- When a reference library changes its behavior, the native functions default to the newest rule and keep the older one
  behind an option; the drop-in adapters follow the installed version (`docs/semantics.md`).
- From 1.0 the public API follows semantic versioning strictly: breaking changes only in a major release.

## Specs and coding agents

Each version is planned in `specs/<version>-<name>/` (a design and a task plan) before code changes, and decisions go
to `docs/decisions.md`, which is append-only. `AGENTS.md` holds the project rules for coding agents (and is a short
summary of the conventions for people too); `CLAUDE.md` imports it for Claude Code. Agents that read `AGENTS.md`
directly (Codex, Cursor, Copilot, Gemini, Kiro) need no other file. Keep `AGENTS.md` under 32 KiB and put file-level
detail in `docs/architecture.md` ("Source layout") instead.

## Releasing

Only the maintainer releases. Nothing here runs from a pull request.

1. The version was set when the version started: `tests/python/test_repo_versions.py` lists every file that names it
   and fails when one is stale. For the release, turn the `CHANGELOG.md` heading into `## X.Y.Z - YYYY-MM-DD`, and set
   `version` and `date-released` in `CITATION.cff` and the version in the README status line (the same test checks
   them against the newest dated heading). The release workflow rejects a heading without a date.
2. Rehearse on TestPyPI: run the **Release** workflow by hand with `target = testpypi`. It builds the wheels and the
   sdist, runs the golden tests against the built wheel, and uploads (files that already exist are skipped).
3. Push the tag `vX.Y.Z`. The workflow checks the tag against the version, runs the golden tests against the
   wheel, publishes to PyPI, and creates the GitHub Release from the CHANGELOG section.
4. The **Release** workflow also publishes the documentation site to GitHub Pages from the newest version tag (jobs
   `docs`, which builds, and `docs-deploy`; if the deploy fails, re-run the failed jobs of the same run). Once,
   before the first such release: in the repository settings set **Pages > Source** to "GitHub Actions", and in
   **Environments > github-pages > Deployment branches and tags** add a tag rule `v*` (the default rule allows only
   the default branch, so a deploy from a tag would be rejected). The CI job `docs` builds the same site on every
   push without publishing it.

When several versions are released together, push the tags one at a time, oldest first, and wait for each
**Release** run to finish: GitHub starts no workflow when more than three tags are pushed at once. The other option
is to tag only the newest version. Which of the two to use is the maintainer's choice. Only the newest version tag
is marked "latest" on GitHub.

The build tools are pinned in `requirements-build.txt` (every build sets `PIP_CONSTRAINT` to it); Dependabot proposes
updates to those four pins.

By contributing you agree that your contribution is licensed under the MIT License.
