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
