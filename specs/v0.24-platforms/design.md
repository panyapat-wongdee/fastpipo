# Design: v0.24 — Python and NumPy versions

## Intent

0.23.0 was released on 22 Dec 2026. The review that followed found no open issue, pull request or alert, and every
scheduled `upstream` run since 14 Dec 2026 passed. What had moved was the platform: Python 3.15 is out, Python 3.10 is
past its end of life, and NumPy 2.6 is at its release candidate. The developer asked for the recommended work and for
Python 3.10 to be dropped (developer, 22 Dec 2026). v0.24 was planned to change no result of any function.

**Change of scope (23 Dec 2026).** An audit of `46442f8` before the release found two wrong results in the drop-ins, so
v0.24 also fixes those (findings 6 and 7) and corrects the speed claims against supervision (finding 8).

**Second change of scope (23 Dec 2026).** SAHI 0.16.0, published the day before, changes the merge rule, and a second audit
found two small defects of the native API (findings 9 to 12). The developer asked for all of it in v0.24 and allowed
breaking API changes, because nobody uses the library in production yet. The default result of the native merge functions
changes with SAHI's.

**Third change of scope (24 Dec 2026).** The developer asked what could be faster with results still equal to the
references, and then for all of the recommended work in v0.24. It changes no result (Task 10).

## Findings and decisions

| # | Finding | Decision |
| --- | --- | --- |
| 1 | Python 3.15.0 was released in October 2026 (3.15.3 on the runners). The cp312 abi3 wheel installs on it, but no CI job runs on it, cibuildwheel builds and tests up to cp314, and the classifiers stop at 3.14. Every reference library of `requirements-test.txt` has cp315 or pure-Python wheels | Support 3.15: a `test (py3.15, numpy 2.x)` leg with the golden tests, `cp315-*` in the cibuildwheel build list (the abi3 wheel is tested on 3.15), the classifier, README and `CONTRIBUTING.md` |
| 2 | Python 3.10 reached its end of life in October 2026. The newest pillow, shapely, scipy, pandas and matplotlib publish no cp310 wheels; torch 2.16 and transformers 5.27 need 3.11 | Drop 3.10: `requires-python = ">=3.11"`, no cp310 wheels, CMake asks for Python 3.11. The oldest tested pair becomes Python 3.11 with NumPy 1.26 (Linux and Windows); NumPy 1.26 stays supported. 0.23.0 stays installable on 3.10 |
| 3 | NumPy 2.6.0rc1 was published on 8 Dec 2026. Every CI job installs `numpy<2.6`, while the package needs only `numpy>=1.26`: the day 2.6.0 is out, users get a NumPy that CI never ran. Raising the cap is not enough: numba 0.68.1, the newest, requires `numpy<2.6`, so with NumPy 2.6 the test requirements do not install and SAHI's numba backend cannot run | Run the full suite on 2.6.0rc1 locally without numba and ensemble-boxes (which imports numba; its goldens skip). The weekly `upstream` workflow gains a job that does the same on the newest NumPy, pre-releases included. The CI cap stays `<2.6` until a numba release supports 2.6 (the `upstream` job that installs the newest numba shows when); then it moves to `<2.7` |
| 4 | The names of required checks carry the pip specifier (`test (py3.12, numpy <2.6)`), so every new NumPy cap renames six required checks | The `test` matrix names the series (`numpy 1.26`, `numpy 2.x`), like `test-platform` already does. The steps that run on the Python 3.12 leg alone test `matrix.python == '3.12'` |
| 5 | The build-tool pins are behind: scikit-build-core 1.1.2 (1.2.1 is out), cibuildwheel 4.3.5 (4.4.0). Dependabot proposes them monthly | Move both. scikit-build-core 1.2 drops Python 3.9 and adds opt-in settings; `minimum-version = "1.1"` keeps the 1.1 behavior. cibuildwheel 4.4.0 updates CPython to 3.14.11 and 3.15.3 and the manylinux and musllinux images; nothing in the configuration changes |
| 6 | supervision 0.33 and later keep the best row of a group of native Inference oriented boxes (`data["native_obb"]`) unchanged, or raise; `fastpipo.supervision.with_nmm` ignored the flag and merged the corners | `with_nmm` hands detections with any native row to supervision. The rule is not reimplemented |
| 7 | The SAHI merge classes took the id of a merged row from the float32 array and its name from the last prediction with that id; SAHI takes the `Category` of the higher-scored prediction (on a tie, the member's) | Take id and name from the prediction SAHI's rule picks, on the float64 scores: the last merged member at the group's highest score. Computed on whole arrays, so tied scores (quantized models) cost little |
| 8 | supervision 0.34 made its own box NMS and NMM much faster; README and `AGENTS.md` state gains measured on 0.33.1 | Say that the figures hold for 0.33.1. The committed results stay as measured; new numbers need the GPU machine |
| 9 | SAHI 0.16.0 merges every listed member in greedy NMM and NMM, lets NMM boxes with equal scores claim each other in sort order, and removes `_recheck_match`. The drop-ins read the missing attribute as SAHI 0.14.1: on random small scenes greedy NMM differed in up to 9% of the calls, NMM in 17% (58% with tied scores). NMS is unchanged | `semantics="sahi"` is the 0.16.0 rule and the default (policy in `CONTRIBUTING.md`); `"sahi_0_15"` and `"sahi_0_14_1"` are the older rules. `recheck_match` goes. The drop-ins follow the installed SAHI (`installed_semantics()`, read from SAHI's code) |
| 10 | Newer supervision 0.34.2, torch 2.16.0, Ultralytics 8.4.254 and transformers 5.27.1; the goldens pass on them unchanged | Move the pins, and the lint and documentation tools |
| 11 | `fpp.non_maximum_weighted` returns NaN for a box without area | Return the box as given; the drop-in already skips it like the reference |
| 12 | The dtype policy took big-endian float64 for "another dtype" and rounded it to float32 | Convert the byte order first (`_checks.native_order`) |

### Required checks of `main`

Branch protection lists checks by name, and the developer changes it. After the first green CI run on the v0.24 commit:

- Remove `test (py3.10, numpy ==1.26.*)`, `test (windows, py3.10, numpy 1.26)` and the four `test (py3.1x, numpy <2.6)`.
- Add `test (py3.11, numpy 1.26)`, `test (py3.11, numpy 2.x)`, `test (py3.12, numpy 2.x)`, `test (py3.13, numpy 2.x)`,
  `test (py3.14, numpy 2.x)`, `test (py3.15, numpy 2.x)` and `test (windows, py3.11, numpy 1.26)`.

That is 19 required checks (18 before, one more Linux leg).

### Not in v0.24

- Free-threaded wheels (`cp314t`, `cp315t`). cibuildwheel keeps skipping them: the extension would have to declare
  that it does not need the GIL, after a review of the thread pool and of every global, and no user has asked.
- A benchmark rerun. The committed results compare with SAHI 0.14.2 and supervision 0.33.1 and stay labeled so; the gains
  over supervision 0.34 (finding 8) and SAHI 0.16.0 are to be measured after the release.
