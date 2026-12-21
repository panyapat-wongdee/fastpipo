# v0.23 Implementation Plan

**Goal:** Move the main reference pins to SAHI 0.15.0 and supervision 0.34.1 and fix the maintenance findings of
`specs/v0.23-maintenance/design.md` without changing any result of the native API.

**Spec:** `specs/v0.23-maintenance/design.md`

## Global Constraints

- No change to any result, default or public signature of the native API; every golden test passes unchanged and is
  never loosened. The drop-ins follow the installed reference, as before.
- `docs/decisions.md` append-only; CHANGELOG 0.23.0 undated (`## 0.23.0 - unreleased`); `AGENTS.md` < 32,768 bytes.
- No push, tag or release unless the developer asks. Commit identity: Panyapat Wongdee <panyapat_wongdee@hotmail.com>,
  no `Co-Authored-By` trailer.

## Task 1: version 0.23.0 and version strings (finding 5) — done 22 Dec 2026

- [x] Version 0.23.0 in every file that names the current version; CHANGELOG section; roadmap in `AGENTS.md` and
      `docs/guide/index.md`; decision-log rows.
- [x] `tests/python/test_repo_versions.py` checks every one of them, the getting-started notebook's stored output
      included; `CONTRIBUTING.md` ("Releasing", step 1) points to the test.

## Task 2: reference pins (findings 1 and 2) — done 22 Dec 2026

- [x] Install SAHI 0.15.0 and supervision 0.34.1 locally and run the full suite with the mmpose and rtmlib wheels.
      22 Dec 2026, Python 3.12, NumPy 2.5.5: 6,658 passed, 175 skipped, none failed.
- [x] Pins in `requirements-test.txt`, `docs/examples/requirements.txt`, `benchmarks/requirements-quick.txt`, the
      `pyproject.toml` extras, the CI comments, the issue form placeholder and `upstream.yml`'s comment.
      `requirements-bench.txt` keeps the versions the committed results were measured with.
- [x] Text that names the pins: `AGENTS.md`, `CONTRIBUTING.md`, `docs/semantics.md` (a section on what the two
      releases changed, the negative-overlap line), `docs/architecture.md`, `benchmarks/harness/references.py`. A rule
      named after the release that introduced it (SAHI 0.14.2's NMM, supervision 0.33's soft-NMS) keeps its name; the
      README and the benchmark pages keep the versions the numbers were measured with; no public docstring names a pin.
- [x] After the push: every CI job passes on the new pins, `golden-legacy` on the unchanged legacy set.
      CI run 50864591433 on 4558d6b: 19 of 19 jobs passed (the macOS arm64 test job got no runner on attempt 1 and
      passed on attempt 2: 6,657 passed, 176 skipped); Windows py3.10 / NumPy 1.26 6,656 passed, 177 skipped;
      `golden-legacy` 4,927 passed, 20 skipped. Notebooks run 50864591108 and CodeQL run 50864590914 passed.

## Task 3: uint8 masks (finding 3) — done 22 Dec 2026

- [x] `test_uint8_masks_are_delegated`: expect supervision's deprecation warning where supervision warns; if
      supervision raises, the drop-in must raise the same type with the same message. The OBB `InferenceSlicer`
      goldens and the oriented-boxes notebook ignore supervision 0.34's "runs the slices one at a time" warning.
- [x] The suite's remaining expected warnings are filtered where they are raised on purpose (supervision's arithmetic
      on the `inf` inputs the delegation tests hand it; Python 3.12's `fork()` warning in the fork test), so a new
      warning in an `upstream` log stands out.

## Task 4: mypy against the built stub (finding 4) — done 22 Dec 2026

- [x] Exact return annotations for `_decode._geometry` and `_mask_merge._crop_args`; mypy clean with the built
      `_core.pyi` and without it.
- [x] `lint` job: build the `_core_stub` target in the clang-tidy build directory, copy `_core.pyi` next to the
      sources, run mypy. Update the `[tool.mypy]` comment, the local steps in `CONTRIBUTING.md` and `.gitignore`.

## Task 5: CodeQL (finding 6, optional, the developer's choice) — done 22 Dec 2026

- [x] Developer, if wanted: **Settings > Code security > Code scanning > CodeQL analysis > Set up > Default**, languages
      C/C++, Python and GitHub Actions, then **Enable CodeQL**. Default setup needs no workflow file. If it is turned
      on, it is not made a required check (it does not report on every push).
      The developer turned it on on 22 Dec 2026; the first analysis (run 50861626650) passed.

## Task 6: release (when the developer says so) — released 22 Dec 2026

- [x] CHANGELOG heading dated, `CITATION.cff` version and date, TestPyPI rehearsal, tag `v0.23.0`.
      Release commit afbc0fd (CI run 50872427420; the two macOS arm64 jobs got no runner on attempt 1 and passed on
      attempt 2). TestPyPI rehearsal run 50875785412: every job passed, goldens on the built wheels Linux 7,338
      passed / 21 skipped, macOS arm64 and Windows 6,657 / 176; 19 files. Tag `v0.23.0` (annotated, on afbc0fd):
      Release run 50882124765, every job passed; PyPI 0.23.0 with 19 files, GitHub Release "FastPiPo 0.23.0" with 19
      assets, the site shows 0.23.0; `pip install fastpipo==0.23.0` from PyPI imports and runs.
