# CLEAR-LeWM v1.0.0 development evaluation

Use the archived v0.9 protocol fields, causal history and 24 fixed manifests in
`manifests/v0.9/`. A development run reports `benchmark_version=v1.0.0-dev`.
Freeze the release evaluator and record its source digest before collecting
numbers for the v1.0.0 table. Keep the v0.8 and v0.9 results under their original
version labels.

## Default comparison

Use PushT, Cube, Reacher and TwoRoom, Moderate and Strict, evaluation seeds
0, 1 and 42, and 100 pairs per manifest. Use batch size 1 and RTX 4090 for the
reference search runs. Fit the default normalizers over the full evaluation file
(`normalization.scope=all`). For the episode-restricted track, publish the
training episode list and its digest and check that the evaluation episodes are
disjoint before describing a result as held out.

| Row | Weight identity | Coverage | Controller |
| --- | --- | --- | --- |
| Paired random | No weights | Four tasks | Same pairs and policy seed as the model |
| Official LeWM | Task-specific releases and SHA-256 in [the checkpoint registry](../docs/OFFICIAL_CHECKPOINTS.md) | Four tasks | Pure CEM, 300 samples, 30 steps, top-k 30 |
| DINOv2 No-Proprio LeWM | Same public checkpoint identity as [the v0.8 audit](../results/v0.8/README.md) | PushT, Cube, TwoRoom | Same pure CEM |
| GCBC Joint LeWM | Same public checkpoint identity as the v0.8 audit | PushT, Cube, TwoRoom | Same pure CEM |
| SADL + INTACT | HF `checkpoints/intact/{four_task,single_task}`, epoch 1 | Four tasks, train seeds 3072/3073/3074 | Direct and Guarded A, separate rows |
| SADL + LeWM | HF `checkpoints/lewm/{four_task,single_task}`, epoch 1 | Four tasks, train seeds 3072/3073/3074 | Pure CEM |

SADL release weights, per-task action statistics and checksums are available in
[DavidSunok/SADL at d44b6a0](https://huggingface.co/DavidSunok/SADL/tree/d44b6a05eeebe8e6c3440f038cb549b058c8c156).
Keep single-task and jointly trained models separate. The four per-task exports
of a jointly trained seed share a learned model. Match the public SADL runtime,
action scaling, history length and planner settings to the exported model.
Compare the adapter's actions or costs on a fixed input with the public runtime
before launching the matrix. Record the HF revision, weight and config hashes,
task, training regime, training seed and evaluation seed in the run inventory.
Aggregate the three evaluation seeds per training seed before computing the
mean and sample standard deviation across training seeds.

The historical v0.8 reference and related-checkpoint coverage amounts to 84 runs
(24 random, 24 official LeWM, 18 DINOv2 and 18 GCBC). The full SADL comparison
above adds 432 runs (288 INTACT and 144 LeWM). Each run uses 100 manifest pairs.
The first integration smoke should exercise one task, a paired random run and
one representative checkpoint per controller before scaling up. Historical
INTACT models can be re-evaluated for a version-to-version comparison when
needed. The v1.0.0 SADL rows require their own public weights and new runs.

## Push-T Pro

Push-T Pro uses the JEPA Dojo simulator, goals and grader contributed by
[@halcdev in PR #10](https://github.com/DavidSunok/CLEAR-LeWM/pull/10). Report
its scores separately with their upstream split and training data. The default
matrix above uses the four CLEAR tasks.
