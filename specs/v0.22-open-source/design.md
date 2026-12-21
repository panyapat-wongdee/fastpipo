# Design: v0.22 — open-source readiness

## Intent

0.3.0 to 0.21.0 were released together on 14 Dec 2026. Before the project is promoted and contributors are invited,
the developer asked for a review of how ready the repository is as an open-source project (structure, documentation,
API, process) and for every finding to be fixed in one version, 0.22.0 (developer, 14 Dec 2026).

The core is in good shape: MIT license with third-party texts, 1,403 Python test functions and 247 C++ test cases,
golden tests against two sets of reference pins, sanitizers, CI on Linux, ARM, Windows and macOS, trusted publishing,
abi3 wheels for four platforms, a documentation site, a security policy with private reporting, secret scanning, and no
secret or private path in the history. The findings are about what a new user or contributor meets first.

## Findings and decisions

| # | Finding | Decision |
| --- | --- | --- |
| 1 | The required checks of `main` named `C++ tests (ASan + UBSan)`, a job that no longer exists: every pull request would wait forever | All 18 CI jobs by their current names (repository setting) |
| 2 | Each row of the README task table had one cell too many; GitHub and PyPI dropped the notebook links | Fix the table |
| 3 | The PyPI summary and the repository description still said "merging of tiled detections"; classifiers listed Linux only; no link to the documentation site | New summary, keywords, classifiers (macOS, Windows, `Typing :: Typed`), Documentation and Source URLs, repository description, homepage and topics |
| 4 | No code of conduct | `CODE_OF_CONDUCT.md`, Contributor Covenant 2.1, the maintainer's commit address as the private contact |
| 5 | No unreleased CHANGELOG section after the release, although `CONTRIBUTING.md` asks for one | `## 0.22.0 - unreleased` |
| 6 | `CONTRIBUTING.md`, the PR template and the "Result mismatch" form named only SAHI and supervision; its `compatibility` label did not exist | Name every reference library; create the label; link Discussions from the issue chooser |
| 7 | The `upstream` job (newest reference releases) last ran on 7 Dec 2026 and failed (448 tests, before v0.18 moved the pins); the scheduled `upstream` and `notebooks` runs did not fire on 14 Dec 2026 | Read a fresh manual run, fix what it shows under the usual rules, keep the job informational |
| 8 | Dependabot security updates were off | On (repository setting) |
| 9 | The docs nav said "Results (v0.19)" for a page that renders v0.19 to v0.21 | "Results" |
| 10 | `import fastpipo` takes about 0.64 s against 0.34 s for NumPy, because the three adapter modules are imported eagerly | Load `sahi`, `supervision` and `ensemble_boxes` on first access (PEP 562); `importlib.metadata` only when needed |
| 11 | No statement of what may change before 1.0 | API stability policy in `CONTRIBUTING.md` (decision log, 14 Dec 2026) |
| 12 | Discussions off, Wiki and Projects on but unused, merged branches kept, no coverage report | Discussions on, Wiki and Projects off, delete merged branches (settings); Python line coverage in one CI job, reported as an artifact, no gate |
| 13 | The README Performance section was a long table that is also on the benchmark page | Five headline rows and five limits, linking the benchmark page and `benchmarks/README.md` |
| 14 | CI tests Python 3.10 and 3.12 only, while wheels are published for 3.10 to 3.14 | A Linux test job for 3.11, 3.13 and 3.14 |
| 15 | Third-party actions are pinned by tag (`@v7`), except the PyPI publish action | Pin every action by commit SHA with the tag in a comment; Dependabot keeps them current |
| 16 | `AGENTS.md` listed the committed benchmark results as v0.19 and v0.20 only, and the roadmap had no v0.22 | Updated |
| 17 | Dependabot alerts #4 (`requirements-bench.txt`) and #7 (`requirements-legacy.txt`): torch 2.11.0, GHSA-rrmf-rvhw-rf47 (low, `torch.jit.script`, fixed in 2.13.0); the security update job fails with `all_versions_ignored` because `dependabot.yml` allows only the build and docs tools | Dismissed as tolerable risk: torch is a test and benchmark dependency only, nothing calls `torch.jit.script`, and both pins are deliberate (previous-reference set; the measuring machine's driver). Decision log, 14 Dec 2026 |
| 18 | CI ran 21 jobs on every push, docs-only pushes included, about 234 runner minutes, and the slowest job took 26.5 min (CI run 133648959302); the Python suite ran on one core of 4-core runners and was 10 to 20 min of every long job, while builds took under 1.5 min. Two `test` legs repeated what others cover, the Debug ASan leg repeated the RelWithDebInfo one, `golden-ml` ran the whole suite again, the goldens ran twice at 4 threads, and a release tag ran the whole CI besides `release.yml` (developer, 15 Dec 2026: fix in v0.22) | pytest-xdist on every core, the `wallclock` guards serially after it; a `changes` job (`tools/ci_changes.py`) so documentation-only changes run only `docs` and the Python 3.12 / NumPy 2.x leg, and the sanitizers and wheel jobs need a C++ or build change; `test` legs py3.10/NumPy 1.26 and 3.11 to 3.14/NumPy 2.x; no Debug ASan; `golden-ml` runs the goldens and the tests that need a model runtime, and the one 4-thread golden run; CI on branches only. Release: xdist in every test step. No ccache (builds are not the cost); no fewer wheel tests (developer's call, not taken) |
| 19 | A review of the documentation, the notebooks and the site before the release (developer, 21 Dec 2026) found: the tiling guide showed `recheck_match=False` as SAHI 0.14.2's NMM although that is the default (0.14.1 needs `True`); the C++ guide asked `find_package` for 0.13 and showed no working code; the Ultralytics tiling guide and four docstrings named only Ultralytics 8.4.222 and used `max_det=300`, the top-down guide and the DETR top-k docstring only transformers 5.26, although the goldens run both releases; `architecture.md` placed the Ultralytics shim under `tests/` and left out two modules; the getting-started notebook printed version 0.19.0; the README license note named three of the eight references; the fusion guide had no introduction and no native example; the guides index held the roadmap in one 1,470-character line; the examples were listed in another order than the guides; references to `docs/semantics.md` were plain text | Fixed; the guides index gets a notebook column and a roadmap list, links replace the plain paths (they work on GitHub and on the site), the site groups Semantics, Architecture and Decisions under "Design" and the changelog and contributing guide under "Project", with index pages and previous/next links. No result, signature or default changes |
| 20 | The README and the guides were long and hard to scan: long paragraphs, no common layout, history and measurements repeated from the semantics and benchmark pages (developer, 21 Dec 2026); the fusion guide still said that most drop-in functions match ensemble-boxes only with distinct scores, which v0.6 changed | Shorter README (1,170 to 832 words, most of the rest are table links) and guides (about a fifth shorter) with one layout: introduction, code, options and differences as lists, "See also". The input rules guide gains the shape, dtype and empty-input rules. The tie sentence corrected. No result, signature or default changes |

## Non-goals

- No change to any result, default or public signature. Lazy imports keep `fastpipo.sahi`, `fastpipo.supervision` and
  `fastpipo.ensemble_boxes` reachable exactly as before.
- No coverage gate and no third-party coverage service without the developer's approval.
- No free-threaded (`cp313t`, `cp314t`) wheels; no macOS x86_64 wheels.
- The `upstream` job stays informational, never a required check.

## Verification

Everything that the release checklist of `CONTRIBUTING.md` and `secret/release-handoff.md` lists, plus: the full
`pytest tests/python`, `tools/gen_api.py --check`, `mkdocs build --strict`, a wheel and an sdist through
`tools/check_dist.py` and `twine check --strict`, the import-time numbers before and after, and a green CI run on
the new jobs (then add their names to the required checks of `main`).
