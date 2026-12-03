# CLEAR-LeWM v0.9 = public v0.8.0 + these patches

Base: CLEAR-LeWM tag `v0.8.0`, commit `e8292bb0eb796f52220c061c2568ec1984a48011`, `third_party/le-wm` at
`8edfeb336732b5f3ce7b8b210d0ba370a09e2cac` (git-free export from
`rppromax2:/data/junhan/intact_appendix_stage_other/clear/v080`, with `clear_lewm/runner.py` reset to the
pristine public file `clear_src/v080_work/runner_v080_pristine.py`).

The full unified diff is `PATCHES_v09_vs_v080.diff`. Its sha256 and the digest of `clear_lewm/*.py` are in
`CLEAR_V09_PROVENANCE.json`. Every v0.9 result records the base commit, the patch hash and the digest of the
`clear_lewm` sources that actually ran. Results are labelled `CLEAR-LeWM v0.9 (RTX 4090)`.

Rules: `eval_rule_20261021` (copied in the package README).

## What changed

| # | File | Change |
|---|---|---|
| 1 | `clear_lewm/causal_history_20261021.py` (new) | Shared causal action-history module, byte-identical to the evaluation packages. Rule (a): history = expert rows `t-K..t-1`, raw-zero left padding before the episode start, executed actions shifted in after every env step, exact block width, NaN is an error. |
| 2 | `clear_lewm/runner.py` | The policy is always wrapped: models with history (`--history-blocks N`, `--history-block-size`) get the causal history; models without history get a NaN placeholder instead of `info['action']`, which v0.8 filled with the dataset's row-t action (a future action). |
| 3 | `clear_lewm/runner.py`, `cli.py`, `v09.py` (new) | `--solver-spec FILE`: a planner spec (data) is applied to the composed solver config, with batch size 1. The private `INTACT_GUARDED_CEM` hook of the INTACT export is gone and the switch is rejected. Guarded A is the spec `guarded_a` and gives the same solver settings as the hook. |
| 4 | `clear_lewm/runner.py` | Numerics: the evaluator sets nothing. `--matmul-precision` is still accepted, but the INTACT runners no longer pass it. TF32, SDPA, determinism and matmul-precision flags are recorded at the start and end of `World.evaluate`. |
| 5 | `clear_lewm/runner.py`, `v09.py`, `validator_20261021.py` (new, shared) | Provenance in every result: `benchmark_version: v0.9` and `benchmark_label`; `clear_v09` (base commit, patch sha256, clear_lewm digest); process, package, GPU and `world.py` identity; sha256 of every imported runtime/upstream/clear file; the resolved solver config; the cost-call trace (Direct = zero calls); and per-episode episode id, start step, padded history slots and outcome. |
| 6 | `clear_lewm/runner.py`, `v09.py` | Reacher: the v0.8 task-termination gate is unchanged. A read-only audit of it is added and recorded as `runtime.reacher_termination_audit`. It counts dm-control LAST timesteps, auto-reset steps, steps without the gate and suppressed terminations, plus the gate state at evaluation start and end. |
| 7 | `clear_lewm/protocols.py` | `protocol_from_dict(..., strict=True)`, which the v0.9 runner uses, requires every protocol field in the manifest. |
| 8 | `manifests/v0.9/` (new) | Copy of `manifests/v0.8/`. Only the four `moderate-seed42-n100.json` files differ: the 3 fields that were missing (`reacher_success_mode: joint`, `reacher_endpoint_threshold_m: 0.015`, `tworoom_goal_side_required: false`) are written out. The values are the code defaults the v0.8 loader filled in, and the completed protocol equals the seed-0/1 Moderate protocol. Pairs and dataset blocks are unchanged (checked). |
| 9 | `clear_lewm/__init__.py`, `pyproject.toml` | Version 0.9.0. |
| 10 | `tests/test_v09.py` (new) | Tests for 1-8. |

Old and new sha256 of the fixed manifests:

| Task | v0.8 `moderate-seed42-n100.json` | v0.9 |
|---|---|---|
| pusht | `dcdce1f5e90c29246b70670d6a61171bd8ba17814bc88726ac65994714c14afa` | `3cc3f28fe59e202258ffddf4b54db47006108926a70c8cf65bf437e21d9320c6` |
| cube | `03f9c3a375707bdcd40d32aa1be26ef15ab2529fe513e67eea59789b36c70d63` | `4fb0d2e5dd725f3747cddb78e4528f499013aed3134955dafd026b7fbaf5ff16` |
| reacher | `1ab745023ffc673aeef2f073aa7b7d1ba2ab00cd0caf39cc392a6a6ff54d387c` | `8e6bdae5c4dbe0966f8772fc3ebdbd03ea3323210ca81fe3e4d123a6270bbac0` |
| tworoom | `216250de76495a17a58bb16538b678408063798c3e4f55381943b79214ac83f6` | `2f570e5da1a8fcc2879b6c66804a4dc279ec70acc7f40dd5c8966fb9c5cfbb10` |

## Not changed (documented)

- **Per-environment CEM random streams: not done.** swm's `CEMSolver` draws all candidates from one generator. The solver is only given the info dict of the environments that replan, not their ids, so per-env streams would need either a change to the pinned stable-worldmodel or a copy of `WorldModelPolicy`'s replanning logic. Either change would also make v0.9 CEM numbers non-comparable with v0.8 and the official protocol. Batch size 1 is enforced and recorded. A cell's CEM stream is still fixed by `policy_seed` together with the manifest.
- **Batched legacy-JEPA criterion fix (audit C3): not ported.** It only matters for solver batch size > 1, which v0.9 jobs never use.
- **Dataset identity.** Manifests keep the v0.8 metadata fingerprint. The package runner also records the content sha256 of the dataset file, cached per host.
- **Model code.** Model code (for example INTACT runtimes with the fixed `rollout_one_step`) comes from `--runtime-dir`, given by the model adapter of the evaluation package. Nothing model-specific is in this tree.
- **Removed from the tree.** `INTACT_TREE_PROVENANCE.txt` (it described the hooked runner of the INTACT export).

## Revision 2026-10-23

`clear_lewm/validator_20261021.py`: Direct cells have no GPU-model or version restriction; search planners keep the RTX 4090 requirement and the version pins. The diff, `patch_sha256` and `clear_lewm_digest` in `CLEAR_V09_PROVENANCE.json` were regenerated. Results produced before this revision record the previous digest (`3d6579da…`) and remain valid.
