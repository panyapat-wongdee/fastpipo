# Design: v0.23 — reference update and maintenance

## Intent

0.22.0 was released on 21 Dec 2026. While releasing it, the developer agreed to move a short list of follow-ups to
v0.23 (developer, 21 Dec 2026) and, when v0.23 started, asked for related work to be added (developer, 22 Dec 2026).
v0.23 changes no result of the native API: the drop-in adapters follow the installed reference, as before.

## Findings and decisions

| # | Finding | Decision |
| --- | --- | --- |
| 1 | The scheduled `upstream` run of 21 Dec 2026 (50782313097) passed every golden test on SAHI 0.15.0 and supervision 0.34.1; CI still pins 0.14.2 and 0.33.1 | Move the main pins to SAHI 0.15.0 and supervision 0.34.1, after reading the diffs (below) and running the goldens locally |
| 2 | The `golden-legacy` job pins SAHI 0.14.1 and supervision 0.32.3, the releases whose rules the native API keeps behind options (`recheck_match=True`, `semantics="supervision_0_32"`) | Keep the legacy set. SAHI 0.14.2 and supervision 0.33.1 leave CI: their rules equal 0.15.0 and 0.34.1 for everything FastPiPo reproduces |
| 3 | supervision 0.34.1 warns that non-bool masks in `Detections` are deprecated and will raise. The only uint8 masks in the suite are the ones `test_uint8_masks_are_delegated` builds on purpose: the drop-in hands them to supervision | The test expects the warning, and if supervision raises instead, expects the drop-in to raise the same error. The adapter keeps delegating |
| 4 | mypy passes in CI because the source tree has no `_core.pyi` (the extension is `Any`). Against the stub that the build generates, 7 `call-arg` errors: `_decode._geometry` and `_mask_merge._crop_args` return tuples of unknown length that are unpacked before more positional arguments | Exact tuple annotations; the `lint` job builds the stub (`_core_stub` target) and runs mypy with it |
| 5 | A version bump touches 12 files, the release steps in `CONTRIBUTING.md` name 2 of them, and tests check 3. The getting-started notebook prints `fpp.__version__`, so its stored output went stale at 0.20, 0.21 and 0.22 | `tests/python/test_repo_versions.py` checks every file that names the current version (the notebook output included); `CONTRIBUTING.md` points to it |
| 6 | No code scanning | Optional: CodeQL default setup is a repository setting; steps for the developer in `tasks.md`. Nothing in the repository depends on it |

### What SAHI 0.15.0 and supervision 0.34.1 changed (read 22 Dec 2026)

- SAHI `postprocess/combine.py`: `_batched_apply` groups categories with a stable `argsort` instead of `np.unique` and
  `np.where` (same categories in the same order, same members in the same order); N = 1 returns early; `_apply_merge`
  no longer writes the grown keeper back into the list. A keeper is never a member of another group (phase 1 assigns
  it), so the write-back was never read: no result changes. `object_prediction_list_to_numpy` builds the same float32
  array in one call.
- SAHI `postprocess/backends.py`: with `auto` on a machine where torchvision is chosen, greedy NMM and IOS NMS on fewer
  than 1,024 boxes run on numba. The benchmarks compare with the numba backend selected explicitly; "vs auto" numbers
  are labeled and are not rerun in v0.23.
- SAHI `slicing.py`: `get_slice_bboxes` rejects a negative overlap ratio. FastPiPo already did (`docs/semantics.md`,
  tiles).
- supervision `detection/overlap/nms.py`: box NMS and greedy NMM process rows in blocks, and masks gain packed and
  cropped paths. Keeper choice, member order and thresholds are the same as 0.33.1.
- supervision `InferenceSlicer` processes the remaining slices sequentially once it sees oriented boxes (a warning);
  the merged result is the same.

### Not in v0.23

- The model-runtime pins (torch 2.15.0, Ultralytics 8.4.231, transformers 5.27.0). The same `upstream` run passed on
  torch 2.16.0, Ultralytics 8.4.251 and transformers 5.27.1, and the weekly job keeps checking them.
- Restructuring `docs/semantics.md` and `docs/architecture.md`. The guides link to their anchors, and no reader has
  reported a problem.
- A benchmark rerun: no kernel changes.
