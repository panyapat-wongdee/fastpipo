# Design: v0.20 — speed as a selling point, and a repository any coding agent can work in

## Intent

The developer wants speed to be something FastPiPo can sell on (11 Dec 2026). The v0.19 run
(`benchmarks/results/v0.19/`, page `docs/benchmarks.md`) shows FastPiPo far ahead where the pitch already is
(greedy NMM postprocess 10–54× vs SAHI numba, oriented fusion 15–38×), but it also shows features where FastPiPo is
about as fast as the library it replaces, or slower. A user who tries one of those features first concludes "not
faster". v0.20 removes those weak spots (approach A) and pushes the end-to-end numbers the pitch already uses (approach
B) by cutting what FastPiPo itself still spends in those pipelines.

The project also moves from Kiro to Claude Code as the agent that works on it, and its agent instructions must work
for any agent: Claude Code, Codex, Cursor, Copilot, Gemini and Kiro itself.

## Decisions (developer, 11 Dec 2026)

- v0.20 does approaches A and B. Multithreading (approach C) is v0.21.
- 1.0 is postponed until the developer says so; more features may come first. The upstream work planned for 1.0
  (pure Python/NumPy fixes in SAHI and supervision) becomes v0.22 (it was moved to v0.21, which then went to
  multithreading).
- The agent move is part of v0.20.
- No release until the developer says so: 0.3.0 to 0.20.0 stay unreleased (this replaces "released together after
  v0.19"; a decision row records it). v0.20 writes CHANGELOG 0.20.0 undated, as every unreleased version.

## Goals

### Part 1: agent-neutral repository (done first, so the speed work runs under the new layout)

1. `AGENTS.md` at the root holds the project instructions: the content of `.kiro/steering/product.md`, `tech.md`,
   `structure.md` (its rules) and `merge-semantics.md` (as a plain pointer: read `docs/semantics.md` before changing
   merge, NMS, NMM or fusion logic). Kiro reads a root `AGENTS.md` as always-included steering (kiro.dev/docs/steering),
   so Kiro keeps working.
2. `AGENTS.md` stays under 32 KiB, Codex's default `project_doc_max_bytes` (the four steering files are 47 KiB today).
   The per-file map of `structure.md` moves to a "Source layout" section of `docs/architecture.md`, and `AGENTS.md`
   keeps the directory-level layout and the layout rules. A test checks the size.
3. `CLAUDE.md` is `@AGENTS.md` plus only what is specific to Claude Code (if nothing is, the import line alone).
4. Specs move from `.kiro/specs/<name>/` to `specs/<name>/` with `git mv` (history kept), and `.kiro/` is removed.
   Live references are updated: `pyproject.toml` `sdist.exclude`, `tools/check_dist.py`
   `WHEEL_FORBIDDEN_PREFIXES` (forbid `specs/`, `AGENTS.md`, `CLAUDE.md` in the wheel and keep them out of the
   sdist), the two docstrings (`_oriented_fusion.py`, `test_v010_api.py`), `CONTRIBUTING.md` and the rule "leave the
   repo maintainable without Kiro" (it becomes "without any agent").
5. `docs/decisions.md` is append-only: old rows keep their `.kiro/specs/...` paths, and one new row says they now live
   under `specs/`.

### Part 2: speed (approaches A and B)

Every change keeps the output bit-exact with the reference it matches today. The golden tests are the proof. A speed-up
that changes one bit is rejected, not relaxed.

**A. Weak spots at the kernel and postprocess level.** Target: each row below is at least 2× faster than its reference
at its level in the v0.20 run, or its benchmark note states the measured reason it cannot be (for example, "80% of
the time is cv2.GaussianBlur, which the reference also calls").

| Row in the v0.19 run | Now | Likely cause, for the builder to confirm by profiling |
| --- | ---: | --- |
| `top_down.full.synthetic` `decode_simcc`, N = 1 to 128 | 0.9–1.1× vs rtmlib | Two passes over the input (finite check, then argmax); `row_argmax` itself only 1.4× vs NumPy |
| `top_down.kernel.synthetic` `row_argmax` | 1.4× vs `np.argmax` + `np.amax` | Scalar loop |
| `top_down.full.synthetic` `decode_vitpose`, rtmlib rule | 0.9–1.1× vs rtmlib | One `cv2.GaussianBlur` call per map and a per-box NumPy DARK loop |
| `merge.nms_kernel.real` class-agnostic, about 150 to 500 boxes | 0.4–0.9× vs powerboxes, 0.7× vs SAHI numba on one image | Fixed cost per call (validation, dispatch, result objects) |
| `tiling.tile_grid_crop.synthetic`, SAHI layout | 1.1× at 1080×1920, 1.5× at 2160×3840 | Fixed cost per call |

The 2× target applies to every case of a row whose reference takes at least 1 ms. Below 1 ms (for example
`decode_simcc` at N = 1, `tile_grid` + `crop_tiles` at 1080×1920) the work is cutting the fixed cost per call, and
the note states what is left (agent's call). The NMS row is measured against SAHI numba, the ratio the row reports;
powerboxes stays faster below about 1,000 boxes, as `AGENTS.md` already says (agent's call). Validation required by
the rules (NaN/inf checks, `TypeError` vs `ValueError`, debug logging of copies) stays on every path. The fixed cost
per call of the native entry points is measured once at N = 10 for every public function and reduced where it is
large, because it decides every small-N row at once.

**B. FastPiPo's own share of the end-to-end pipelines.** Target: the part of each pipeline that is not inference
shrinks by at least half, or the note states why not.

| Pipeline in the v0.19 run | FastPiPo's share now |
| --- | --- |
| `fusion.oriented.e2e.tta` | rotated fusion 51 ms on top of 153 ms inference (P0897) |
| `masks.e2e.inference_slicer`, `compact=False` | `with_nmm` 199 ms |
| `tiling.sliced_sahi.*` `sahi_adapter` | drop-in 3.7–23 ms vs the array path 0.9–3.3 ms; the rest is `ObjectPrediction` handling |

Only FastPiPo's own code counts as its share (agent's call): `merge_tiles`, and in the drop-in the conversion between
`ObjectPrediction` lists and arrays that `fastpipo.sahi` does. SAHI's slicing, batching and `torch.cat().cpu()` in the
existing variants stay as they are, so the one-line change keeps meaning one line; no variant replaces SAHI code
around the merge.

The Ultralytics rows are out of scope (agent's call, from the decision rows of 9 Dec 2026 that removed
`fastpipo.ultralytics`). `ultralytics.e2e.mosaic` and the payload variant of `ultralytics.postprocess.synthetic` time
the test-only shim in `benchmarks/harness/ultralytics_shim.py`, which no user can call. On GPU it copies device tensors
to the host, so it loses to Ultralytics' merge, which stays on the device. Closing that gap would need either a shipped
adapter or GPU work, and both are non-goals. The shipped path, `fpp.merge_tiles(semantics="ultralytics")` on arrays,
is already 2.4–3.9×.

### Part 3: measurement and claims

6. The benchmarks touched by Part 2 gain the variants they need (the inference floor, the fixed cost per call) and
   are rerun on the measuring machine as `benchmarks/results/v0.20/` with the v0.19 pins. Benchmarks that Part 2
   does not touch are not rerun; the page says which run each table comes from.
7. Claims in `README.md`, `docs/guide/`, `AGENTS.md` ("Selling point") and the claim inventory in
   `benchmarks/README.md` are updated to the new numbers. The rules "do not pitch fast NMS" and "do not pitch CPU or
   edge speed" stay.
8. CHANGELOG 0.20.0, version 0.20.0, decision rows (roadmap, agent move, any target that was missed and why).

## Non-goals

- Multithreading (v0.21), GPU kernels, running inference.
- API changes. A new optional parameter is allowed only if a target cannot be met without it, with a decision row.
- SAHI's drop-in on masks (`masks.postprocess.sahi_dropin`, 1.0×): the merge goes through SAHI's own polygon code
  by decision (v0.8 scope). It stays as it is, and its note already says so.
- End-to-end rows where inference takes almost all the time (MONAI 3D, sparse images). Their notes already say so.
- Beating OpenCV at resizing, or a "fast NMS" pitch.

## Anti-goals

- Any loss of bit-exactness, or a golden test loosened to let a speed-up through.
- Numbers that look better because the benchmark changed (for example, a reference variant made slower). A benchmark
  may gain variants; existing variants keep what they measure.
- Agent files that only one agent reads, or instructions duplicated in two places that can drift apart.

## Constraints

- Everything in the decision log stays binding; C++17; nanobind; no NumPy C API; one wheel for NumPy 1.26 and 2.x.
- MSVC and ARM builds stay green: SIMD goes through the existing dispatch (`include/fastpipo/detail/cpu.hpp`) with a
  scalar baseline that is tested against the SIMD path, as v0.11 did for the bilinear kernel.
- The measuring machine is shared. The v0.19 busy rule applies.
- The developer pushes; CI results arrive after a push.

## Left to the builder

- How each row is made faster, once profiled (SIMD, fusing passes, batching cv2 calls, vectorizing DARK across boxes,
  trimming validation, avoiding copies). Each is checked against the goldens.
- The exact wording of `AGENTS.md` and the trimmed layout.
- Whether `CLAUDE.md` needs anything besides the import.
