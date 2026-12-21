# v0.22 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the repository ready for outside users and contributors (findings 1 to 16 of
`specs/v0.22-open-source/design.md`) without changing any result.

**Spec:** `specs/v0.22-open-source/design.md`

## Global Constraints

- No change to any result, default or public signature; every golden test passes unchanged and is never loosened.
- `docs/decisions.md` append-only; CHANGELOG 0.22.0 undated (`## 0.22.0 - unreleased`); `AGENTS.md` < 32,768 bytes.
- `-Werror` / `/WX`, clang-format, clang-tidy, mypy, ASan/UBSan/TSan stay green; MSVC, macOS arm64, musl, aarch64 build.
- No push, tag or release unless the developer asks. Commit identity: Panyapat Wongdee <panyapat_wongdee@hotmail.com>,
  no `Co-Authored-By` trailer.

## Task 1: settings, community files and text (findings 1 to 6, 8, 9, 11, 12 settings, 13, 16, 17) — done 14 Dec 2026

- [x] Repository settings: required checks, description, homepage, topics, Discussions, Wiki, Projects, delete merged
      branches, Dependabot security updates, `compatibility` label, the two "(temporary)" workflows disabled.
- [x] README table, documentation link, shorter Performance section; pyproject metadata; `CITATION.cff` url.
- [x] `CODE_OF_CONDUCT.md`; API stability policy in `CONTRIBUTING.md`; reference-neutral contributing text, PR
      template and issue forms; docs nav label.
- [x] Version 0.22.0 in `pyproject.toml`, `CMakeLists.txt`, `python/fastpipo/__init__.py`, `src/bindings/module.cpp`,
      `tests/cmake/consumer/CMakeLists.txt`, `tests/python/test_greedy_nmm_validation.py`, `docs/architecture.md`; CHANGELOG section; roadmap in `AGENTS.md` and
      `docs/guide/index.md`; decision-log rows.
- [x] Dependabot alerts #4 and #7 (torch 2.11.0, low) dismissed as tolerable risk with the reason (finding 17).
- [x] After the next push: the CI `docs` job (`mkdocs build --strict`, not runnable on the Windows machine) and the
      `package` job (`twine check --strict` on the new classifiers and URLs) pass. CI run 49303198295 on `84ef223`:
      every job passed.

## Task 2: the `upstream` job (finding 7)

- [x] Manual run of 14 Dec 2026 (https://github.com/panyapat-wongdee/fastpipo/actions/runs/49292292640): 7,300 passed,
      21 skipped, none failed, on SAHI 0.14.2, supervision 0.33.3, ensemble-boxes 1.0.11, Ultralytics 8.4.238,
      transformers 5.27.1, torch 2.15.0, torchvision 0.29.2, NumPy 2.5.5, numba 0.68.1, shapely 2.2.0, OpenCV
      5.1.0.95. The failures of 7 Dec 2026 were the pre-v0.18 pins; nothing to fix.
- [ ] If a later run fails: group the failures by library and installed version (the job log lists them). A reference that
      changed behavior gets "newest rule by default, older rule behind an option" (AGENTS.md, "Reference versions"),
      a `docs/semantics.md` entry and new pins; a FastPiPo bug gets a fix. Make the failing case report its cause
      before changing code.
- [x] On the next Monday, check that the scheduled `upstream` (03:17 UTC) and `notebooks` (05:00 UTC) runs fire. If
      they do not, record it in the decision log and keep `workflow_dispatch` as the fallback.
      Both fired on 21 Dec 2026 on 6647b43, late as GitHub's schedule often is (14 Dec: 16 and 17 hours late):
      `upstream` run 4 (https://github.com/panyapat-wongdee/fastpipo/actions/runs/50782313097) started at 10:39 UTC,
      7,328 passed, 21 skipped, none failed, plus the 4 wall-clock tests, on SAHI 0.15.0, supervision 0.34.1,
      ensemble-boxes 1.0.11, Ultralytics 8.4.251, transformers 5.27.1, torch 2.16.0, torchvision 0.29.2, NumPy 2.5.5,
      numba 0.68.1, shapely 2.2.0, OpenCV 5.1.0.95; `notebooks` run 14
      (https://github.com/panyapat-wongdee/fastpipo/actions/runs/50800764785) started at 12:28 UTC, all nine notebooks
      ran. No later run has failed, so the box above has nothing to do yet.

## Task 3: lazy adapter imports (finding 10)

- [x] Measure first: `python -X importtime -c "import fastpipo"` (cumulative time of `fastpipo`, and of NumPy alone).
- [x] `python/fastpipo/__init__.py`: drop the eager `from . import ensemble_boxes, sahi, supervision`; a module-level
      `__getattr__` imports them on first access and caches them; `__dir__` keeps them listed; `__all__` unchanged;
      a `TYPE_CHECKING` import keeps mypy and the stubs right. `from fastpipo import sahi` and
      `fastpipo.sahi.register()` keep working.
- [x] `python/fastpipo/_sv_compat.py`: import `importlib.metadata` inside the function that reads a version. Check
      the private modules `ensemble_boxes.py` imports for work done at import time.
- [x] Test (new file under `tests/python/`): in a subprocess, `import fastpipo` leaves `fastpipo.sahi`,
      `fastpipo.supervision`, `fastpipo.ensemble_boxes` and `importlib.metadata` out of `sys.modules`; each adapter is
      then reachable as an attribute and by `from fastpipo import ...`; `dir(fastpipo)` lists them.
- [x] Full `pytest tests/python`, mypy, `tools/gen_api.py --check`. Put the before and after import times in the
      commit message and the CHANGELOG. Done 14 Dec 2026 (Linux, Python 3.12, NumPy 2.5.5): 6,630
      passed, 175 skipped, none failed; mypy clean; FastPiPo's own import time after NumPy 43.9 -> 21.4 ms (median of 25
      fresh processes); the total with NumPy, about 0.24 s, is dominated by NumPy on that machine.

## Task 4: coverage (finding 12)

- [x] `pytest-cov` pinned (in `requirements-test.txt` or a new `requirements-cov.txt`); `[tool.coverage.run]
      source_pkgs = ["fastpipo"]` in `pyproject.toml` (the CI jobs install the package non-editable).
- [x] One Linux `test` job (py3.12, NumPy 2.x) runs with `--cov --cov-report=term --cov-report=xml` and uploads
      `coverage.xml` as an artifact. No gate, no third-party service, unless the developer approves.
- [x] Run it locally once and put the total in the commit message. 14 Dec 2026 (Linux, Python 3.12, NumPy 2.5.5):
      96%, 6,192 statements, 267 missed. CI run 133648959302: the same total, artifact `coverage-py3.12-numpy2`
      uploaded.

## Task 5: Python 3.11, 3.13 and 3.14 in CI (finding 14)

- [x] `.github/workflows/ci.yml`: Linux test jobs for 3.11, 3.13 and 3.14 with NumPy `<2.6` (NumPy 1.26 has no 3.13
      wheels), the same steps and `FASTPIPO_REQUIRE_REFERENCES` as the existing `test` job. If a reference library has
      no release for 3.14 yet, run the non-golden tests there and say why in a comment, not by skipping silently.
      Prepared 14 Dec 2026: every pin of `requirements-test.txt` has wheels for 3.11, 3.13 and 3.14, so the new legs run
      the full suite. Locally (Linux, NumPy 2.4.6 on 3.11, 2.5.5 on 3.13 and 3.14): 6,629 passed, 175 skipped on each;
      the one failure on 3.13 and 3.14, the committed API pages (`BatchMeta.index` inherits a stdlib docstring that 3.13
      rewrapped), is fixed in `tools/gen_api.py`; the wall-clock guard that failed while four suites shared the machine
      passes alone (1.9 to 2.1 s, limit 6 s). CI run 133648959302 on `bc6f61c` (15 Dec 2026), all 21 jobs green:
      py3.11 6,631 passed / 174 skipped, py3.13 6,631 / 174, py3.14 6,631 / 174.
- [x] After the first green run, add the new job names to the required checks of `main`
      (`gh api -X PATCH repos/panyapat-wongdee/fastpipo/branches/main/protection/required_status_checks`) and update
      `CONTRIBUTING.md` ("Pull requests") and the CI row of `AGENTS.md`.

## Task 6: actions pinned by commit SHA (finding 15)

- [x] Every `uses:` in `.github/workflows/*.yml` names a full commit SHA with the tag in a trailing comment
      (`actions/checkout@<sha>  # v7`), resolved with `gh api repos/<owner>/<repo>/git/ref/tags/<tag>` (dereference
      annotated tags). Dependabot's `github-actions` entry already updates them.
      Prepared 14 Dec 2026 with `git ls-remote` (no `gh` on that machine): 48 `uses:` lines in 4 workflows, each SHA the
      commit of the major tag in use, the comment its full release (checkout v7.0.1, setup-python v7.1.0, cache
      v6.1.0, upload-artifact v7.0.2, download-artifact v8.0.2, upload-pages-artifact v5.0.0, deploy-pages v5.0.1,
      cibuildwheel v4.3.5; gh-action-pypi-publish v1.14.3 was already pinned and matches). CI run 133648959302 on
      `bc6f61c` passed every job with the pinned actions; the Release run with `target = none` is still to do.
- [x] CI and a manual Release run with `target = none` pass. Release run 133687111684 on `6647b43` (15 Dec 2026):
      all 8 build and test jobs green with the pinned actions, publish jobs skipped as intended.

## Task 8: CI and release time (finding 18, added 15 Dec 2026)

- [x] `pytest-xdist` in `requirements-test.txt`, `requirements-legacy.txt`, the `test` extra and cibuildwheel's
      `test-requires`; marker `wallclock` on `test_performance_guards.py`; every workflow test step runs
      `-n auto -m "not wallclock"`, then `-m wallclock` serially; cibuildwheel's test command `-n auto`.
- [x] `tools/ci_changes.py` and the `changes` job: `code` (not documentation only) and `native` (C++ core, build, wheel
      contents). Non-matrix jobs use a job-level `if`; matrix jobs skip their steps through `env.RUN`, so every leg
      keeps reporting its check name. Tests: `tests/python/test_ci_changes.py`, three checks in `test_workflows.py`.
- [x] `test` legs: py3.10 + NumPy 1.26, py3.11 to 3.14 + NumPy 2.x (the py3.10 + NumPy 2.x and py3.12 + NumPy 1.26 legs
      go); `cpp-sanitizers` without the Debug ASan leg; `golden-ml` runs `tests/python/golden` and the tests that need a
      model runtime, plus the one 4-thread golden run; CI on branch pushes only.
- [x] Locally (Linux, Python 3.12, NumPy 2.5.5, 4 workers): 6,626 passed, 175 skipped in 6 min 42 s, then the 4
      wall-clock guards serially in 6.6 s (the serial run took 21 to 24 min on that machine).
- [x] CI after the push: every job green, the new times; the developer removes `test (py3.10, numpy <2.6)`,
      `test (py3.12, numpy ==1.26.*)` and `C++ tests (ASan + UBSan, Debug)` from the required checks of `main` and adds
      `test (py3.11, numpy <2.6)`, `test (py3.13, numpy <2.6)`, `test (py3.14, numpy <2.6)` (Task 5). CI run
      133672372288 on `3d0521d` (15 Dec 2026): 19 jobs green, no error; 14.0 min from first to last log line (26.5
      before), about 124 runner minutes (234 before); slowest job `golden-ml` 13.8 min; coverage still 96%. Required
      checks updated by the developer the same day.
- [x] A Release run with `target = none` passes (with Task 6's). Run 133687111684 on `6647b43`, 27.3 min: wheels
      8.9 to 15.0 min (cibuildwheel, tests with `-n auto`), goldens on the built wheels 8.3 to 12.2 min, sdist 1.8 min;
      no error. CI run 133686684310 on the same commit, a documentation-only change (`CHANGELOG.md`, `tasks.md`):
      `changes` gave `code=false`, so only `docs` and the py3.12 / NumPy 2.x leg worked (11.1 min, about 12 runner
      minutes); the other legs skipped their steps and kept their checks green.

## Task 9: documentation review (finding 19, added 21 Dec 2026)

- [x] Guides, README, `architecture.md`, `CONTRIBUTING.md`, the notebooks and `mkdocs.yml` as finding 19 lists; the
      docstrings that named one reference release name both, and `docs/api/` is regenerated. The getting-started
      notebook's cells were run again (Python 3.12, NumPy 2.5.5): every output equal to the committed one except the
      version line, which is the only change.
- [x] `python tools/gen_api.py --check`, `NO_MKDOCS_2_WARNING=1 mkdocs build --strict` (with anchor validation: every
      new link and anchor resolves) and the documentation tests pass; every code example that changed was run.
- [x] Finding 20: README and guides shortened to one layout; `mkdocs build --strict` and the documentation tests
      pass, the changed examples run, no inline code is split across lines.

## Task 7: before handing over

- [x] Full `pytest tests/python` with `requirements-test.txt`, `python tools/gen_api.py --check`,
      `NO_MKDOCS_2_WARNING=1 mkdocs build --strict`, a wheel and an sdist through `python tools/check_dist.py`. 14 Dec 2026 on `9d896de` (Linux,
      Python 3.12, NumPy 2.5.5): 6,630 passed, 175 skipped, none failed; API pages current; the site builds; wheel and
      sdist pass `twine check --strict`, `abi3audit --strict` and `check_dist.py`.
- [x] CHANGELOG `## 0.22.0 - unreleased` covers every task; decision-log rows for tasks 2 (if anything changed), 3, 4,
      5 and 6. Nothing changed for task 2.
- [x] The release itself follows `CONTRIBUTING.md`, "Releasing", when the developer says so. 21 Dec 2026: TestPyPI
      rehearsal run 50839159063 on `1aa50eb` (attempt 1: the macOS arm64 wheel job got no runner; attempt 2 green, 19
      files on TestPyPI). Tag `v0.22.0` on `1aa50eb`, Release run 50849477726 green (27 min): goldens on the built
      wheels, 19 files on PyPI, the GitHub Release, and the documentation site built and deployed by the Release
      workflow for the first time (it shows 0.22.0). `pip install fastpipo==0.22.0` from PyPI works.
