# v0.24 Implementation Plan

**Goal:** Support Python 3.15, test NumPy 2.6 before its release, drop Python 3.10, move the build tools, and stop
the required-check names from changing with each NumPy cap, without changing any result.

**Spec:** `specs/v0.24-platforms/design.md`

## Global Constraints

- No change to any result, default or public signature; every golden test passes unchanged and is never loosened.
- `docs/decisions.md` append-only; CHANGELOG 0.24.0 undated (`## 0.24.0 - unreleased`); `AGENTS.md` < 32,768 bytes.
- No push, tag or release unless the developer asks. Commit identity: Panyapat Wongdee <panyapat_wongdee@hotmail.com>,
  no `Co-Authored-By` trailer.

## Task 1: version 0.24.0 — done 22 Dec 2026

- [x] Version 0.24.0 in every file `tests/python/test_repo_versions.py` checks; CHANGELOG section; roadmap in
      `AGENTS.md` and `docs/guide/index.md`; decision-log rows.

## Task 2: Python 3.11 to 3.15 (findings 1 and 2) — done locally 22 Dec 2026

- [x] `requires-python = ">=3.11"`, classifiers 3.11 to 3.15, cibuildwheel `cp311-*` to `cp315-*`, CMake
      `find_package(Python 3.11 ...)`; README, `CONTRIBUTING.md`, `AGENTS.md` and `docs/architecture.md`.
- [x] CI: `test` legs py3.11 × NumPy 1.26 and py3.11 to 3.15 × NumPy 2.x; `test-platform` Windows py3.11 × NumPy 1.26.
- [x] Locally, the full suite with the mmpose and rtmlib wheels on Python 3.15 (NumPy 2.x) and on Python 3.11 with
      NumPy 1.26, the CI install steps unchanged. 22 Dec 2026: Python 3.15.3, NumPy 2.5.5: 6,658 passed, 175 skipped;
      Python 3.11.18, NumPy 1.26.4: 6,657 passed, 176 skipped; the wallclock guards passed on both.

## Task 3: NumPy 2.6 and check names (findings 3 and 4) — done locally 22 Dec 2026

- [x] Locally, the full suite on NumPy 2.6.0rc1 (Python 3.12) without numba and ensemble-boxes. 22 Dec 2026: 4,972
      passed, 1,024 skipped (the numba and ensemble-boxes goldens). One wallclock guard (oriented fusion with many
      labels, limit 6 s) failed while two other full runs loaded the machine; alone it passed three times, the four
      guards passed, and the fusion took 0.9 s on both NumPy 2.6.0rc1 and 2.5.5.
- [x] `upstream.yml` job `numpy-pre`: the pinned references on the newest NumPy with pre-releases, without numba and
      ensemble-boxes (it imports numba).
- [x] The `test` check names give the NumPy series; `tests/python/test_workflows.py` follows. The cap stays `<2.6`.

## Task 4: build tools (finding 5) — done locally 22 Dec 2026

- [x] scikit-build-core 1.2.1 in `requirements-build.txt`; cibuildwheel 4.4.0 by commit SHA in `ci.yml` and
      `release.yml` (`git ls-remote`, annotated tag dereferenced).
- [x] Local build and `tools/check_dist.py` on a wheel and the sdist built with the new pins. 22 Dec 2026: `python -m
      build` with scikit-build-core 1.2.1, a wheel from the sdist, `twine check --strict`, `abi3audit --strict` and
      `check_dist.py` passed; the metadata says `Requires-Python: >=3.11` and lists 3.11 to 3.15. cibuildwheel 4.4.0
      `--print-build-identifiers` lists cp311 to cp315 on every platform, no cp310 and no free-threaded build (no
      container engine here to build the Linux wheels).

## Task 5: checks and CI

- [x] Docs, workflow and agent-file tests; `mkdocs build --strict`; `gen_api --check`. 22 Dec 2026, the 0.24.0 build
      on Python 3.12, NumPy 2.5.5: 6,658 passed, 175 skipped; wallclock 4 passed. No package source changed but the
      version strings, so mypy was not rerun.
- [x] After the push (developer): every CI job passes, the wheel jobs included (`wheel-platform` runs on a build
      change). CI run 51029943978 on 297e3b1: 20 of 20 jobs passed (both macOS arm64 jobs got no runner on attempt
      1 and passed on attempt 3). py3.15 / NumPy 2.x 6,659 passed, 174 skipped; py3.11 / NumPy 1.26 6,658 passed,
      175 skipped; py3.11 / NumPy 2.x 6,659 passed, 174 skipped; Windows py3.11 / NumPy 1.26 6,656 passed, 177
      skipped; macOS arm64 6,657 passed, 176 skipped; the wheel jobs built and checked
      `fastpipo-0.24.0-cp312-abi3-macosx_11_0_arm64.whl` and the Windows wheel with cibuildwheel 4.4.0. Notebooks and
      CodeQL passed.
- [x] Developer: change the required checks of `main` as listed in the design ("Required checks of `main`").
      Done 22 Dec 2026: 19 required checks, each a job of CI run 51029943978 that passed.
- [ ] Developer, when releasing: the TestPyPI rehearsal builds cp311 and cp312-abi3 wheels (12 wheels and the sdist,
      was 18 and the sdist) and tests the abi3 wheel on 3.15.
