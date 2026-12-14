<p align="center">
  <img src="assets/v1.0.0/readme-hero.png" width="100%" alt="CLEAR-LeWM v1.0.0 Moderate and Strict task-semantic evaluation">
</p>

<p align="center"><sub>v1.0.0 Strict SR is shown as official LeWM / paired random, rounded from the mean over seeds 0, 1, and 42.</sub></p>

<h1 align="center">CLEAR-LeWM</h1>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-1.0.0-f26b5e" alt="v1.0.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-101828" alt="MIT License"></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-pytest%20%2B%20ruff-15803d" alt="pytest and ruff CI"></a>
  <a href="results/v1.0.0"><img src="https://img.shields.io/badge/protocol-v1.0.0-e5b94f" alt="v1.0.0 protocol"></a>
  <a href="manifests/v0.9"><img src="https://img.shields.io/badge/modes-Moderate%20%7C%20Strict-65ae6e" alt="Moderate and Strict"></a>
</p>

<p align="center">
  <strong>Minimal evaluator repair when comparability matters. Task-semantic precision when completion matters.</strong><br>
  CLEAR-LeWM removes pre-solved cases, repairs demonstrated evaluator defects,
  freezes paired manifests, and exposes every success decision for audit.
</p>

<p align="center">
  <a href="mailto:luoliibaqi4747@gmail.com"><strong>Junhan Sun</strong></a><sup>1</sup>
  &nbsp;&nbsp;
  <strong>Guofeng Zhang</strong><sup>1,&#8224;</sup>
  &nbsp;&nbsp;
  <strong>Hao Zhao</strong><sup>2,&#8224;</sup><br>
  <sub><sup>1</sup>State Key Laboratory of CAD&amp;CG, Zhejiang University &nbsp;|&nbsp;
  <sup>2</sup>Tsinghua University &nbsp;|&nbsp;
  <sup>&#8224;</sup>Corresponding authors</sub>
</p>

<p align="center">
  <a href="https://davidsunok.github.io/CLEAR-LeWM/"><strong>Website</strong></a> &middot;
  <a href="https://github.com/DavidSunok/CLEAR-LeWM/releases"><strong>Releases</strong></a> &middot;
  <a href="#reference-results"><strong>Results</strong></a> &middot;
  <a href="#two-auditable-modes"><strong>Modes</strong></a> &middot;
  <a href="docs/V1_EVALUATION.md"><strong>Specification</strong></a> &middot;
  <a href="docs/SUBMITTING_RESULTS.md"><strong>Submit Results</strong></a> &middot;
  <a href="checkpoints/official-v0.5.json"><strong>Checkpoints</strong></a>
</p>

## Results at a glance

<p align="center">
  <a href="assets/v1.0.0/comparison-single.png">
    <img src="assets/v1.0.0/comparison-single.png" width="100%" alt="CLEAR v1.0.0 four-task comparison: task-specific SADL+INTACT E1 Direct and Guarded A alongside LeWM, DINOv2, and GCBC pure-CEM references in Moderate and Strict modes">
  </a>
</p>
<p align="center">Single-task SADL+INTACT E1. Red marks the best SR for each task and mode.</p>

<p align="center">
  <a href="assets/v1.0.0/comparison-joint.png">
    <img src="assets/v1.0.0/comparison-joint.png" width="100%" alt="CLEAR v1.0.0 four-task comparison: unified shared-encoder SADL+INTACT E1 Direct and Guarded A alongside labeled single-task pure-CEM references in Moderate and Strict modes">
  </a>
</p>
<p align="center">Joint SADL+INTACT E1. CEM references are single-task, not epoch-matched. <a href="results/v1.0.0/README.md">Protocol and seed statistics</a>.</p>

## News

- **2026-12-04** - Released [v1.0.0](https://github.com/DavidSunok/CLEAR-LeWM/releases/tag/v1.0.0) with [372 RTX 4090 runs](results/v1.0.0/README.md) including the public SADL+INTACT checkpoints. [@kws0402](https://github.com/kws0402) contributed episode-scoped normalization in [PR #9](https://github.com/DavidSunok/CLEAR-LeWM/pull/9). [@halcdev](https://github.com/halcdev) contributed optional Push-T Pro in [PR #10](https://github.com/DavidSunok/CLEAR-LeWM/pull/10).
- **2026-09-14** - Added [public INTACT Direct and Guarded A results](results/v0.8/intact-inference.md) on the frozen CLEAR v0.8 Moderate/Strict manifests (RTX 4090, three training seeds and three evaluation seeds).
- **2026-09-13** - Added the [INTACT paper](https://arxiv.org/abs/2607.26056) citation for researchers building on CLEAR-LeWM's auditable evaluation.
- **2026-09-09** - Merged [PR #7](https://github.com/DavidSunok/CLEAR-LeWM/pull/7) from [@ma-kjh](https://github.com/ma-kjh), adding configurable Adam and DINO-WM optimizer profiles, device-safe `stable-worldmodel==0.1.0` support, and deterministic planner regression tests while keeping CEM canonical.
- **2026-08-28** - Released [v0.8.0](https://github.com/DavidSunok/CLEAR-LeWM/releases/tag/v0.8.0), closing the Reacher action-repeat termination leak and publishing an audited 84-run RTX 4090 reference matrix with corrected documentation and media.
- **2026-07-24** - Accepted the first community result submission in [PR #1](https://github.com/DavidSunok/CLEAR-LeWM/pull/1) from [@zerotul782231](https://github.com/zerotul782231), covering DINOv2 No-Proprio and GCBC Joint LeWM checkpoints under the frozen v0.5 protocol.
- **2026-07-23** - Released [v0.5.1](https://github.com/DavidSunok/CLEAR-LeWM/releases/tag/v0.5.1) with the complete three-seed, 48-run reference matrix after [v0.5.0](https://github.com/DavidSunok/CLEAR-LeWM/releases/tag/v0.5.0) unified the benchmark around separate Moderate and Strict modes.
- **2026-07-22** - Released [v0.3.0](https://github.com/DavidSunok/CLEAR-LeWM/releases/tag/v0.3.0), introducing task-semantic completion rules, deterministic manifests, matched random controls, and task-specific audit guides.
- **2026-07-21** - Released [v0.2.1](https://github.com/DavidSunok/CLEAR-LeWM/releases/tag/v0.2.1) with audited FAST loading and explicit runtime modes after [v0.2.0](https://github.com/DavidSunok/CLEAR-LeWM/releases/tag/v0.2.0) established the reproducible three-tier evaluation standard.
- **2026-07-21** - Published [v0.1.0](https://github.com/DavidSunok/CLEAR-LeWM/releases/tag/v0.1.0), the initial four-task CLEAR-LeWM evaluation release with deterministic manifests, initial-success filtering, and paired random baselines.

<p align="center">
  <a href="assets/v1.0.0/overview-1080p.mp4">
    <img src="assets/v1.0.0/overview-preview.gif" width="100%" alt="CLEAR-LeWM v1.0.0 Moderate and Strict overview">
  </a>
</p>

> [!IMPORTANT]
> CLEAR-LeWM is an independent community evaluation project, not an official
> LeWM release. It reevaluates pinned official LeWM checkpoints and preserves
> their provenance. Official LeWM and paired random define the reference table;
> related public checkpoints are reported separately as independently rerun
> comparisons.

> [!NOTE]
> v0.8 closed a Reacher evaluator leak: dm-control task termination is disabled
> before rollout and reapplied after reset or model recompilation, so CLEAR owns
> the full success decision. Historical v0.5 remains available as the immutable
> [`v0.5.1` release](https://github.com/DavidSunok/CLEAR-LeWM/releases/tag/v0.5.1)
> and under [`results/v0.5/`](results/v0.5/).

> [!WARNING]
> Published comparisons use **solver batch size 1**. Batch 16 changes CEM
> random-number ordering and is a development throughput mode, not a matched
> reference setting.

## Why CLEAR-LeWM

The historical stack mixes genuinely difficult control with evaluator effects:
initially solved start-goal pairs, incorrect Reacher angle topology, early
dm-control termination before CLEAR can score the rollout, and a TwoRoom
rewrite whose endpoint-only collision check can admit an invalid wall crossing.
Cube also has a high random floor because many sampled windows do not move the
cube.

CLEAR-LeWM separates two scientific questions instead of forcing one rule to
answer both.

## Two auditable modes

| Mode | Scientific question | Design rule |
|---|---|---|
| **Moderate** | Does a method improve LeWM after fixing evaluator bugs and trivial cases? | Change as little as possible; preserve released PushT and Cube predicates. |
| **Strict** | Does the rollout precisely complete the task-relevant physical goal? | Score the object or endpoint, tighten geometry, and require short persistence where appropriate. |

| Task | v1.0.0 Moderate | v1.0.0 Strict |
|---|---|---|
| **PushT** | pusher + T position `<20 px`; T angle `<20 deg`; first hit | T only `<10 px / 10 deg`; hold 3 |
| **Cube** | cube center `<=4 cm`; first hit | cube center `<=3 cm` + 24-fold orientation `<=15 deg`; hold 3 |
| **Reacher** | periodic shoulder + bounded wrist `<0.05 rad`; first hit | fingertip endpoint `<=1 cm`; hold 2 |
| **TwoRoom** | clean cross-room pair; swept disk; endpoint `<16 px` | valid legal crossing + goal side + endpoint `<8 px` |

Moderate is the closest corrected continuation of the released benchmark.
Strict is the stronger semantic claim. They must be reported as separate
columns. Exact inequalities and runtime gates are normative in
[`EVALUATION_SPEC_V08.md`](EVALUATION_SPEC_V08.md). The [v1.0.0 evaluation record](docs/V1_EVALUATION.md) specifies the frozen v0.9 manifests, causal history and checkpoint settings.

## Reference results

The primary table uses pinned official high-epoch LeWM checkpoints and paired
random policies. All runs were independently executed on RTX 4090 GPUs with
100 episodes, `300 x 30` CEM, top-k 30, solver batch size 1, and strict 303/303
tensor loading.

### Moderate: seeds 0, 1, and 42

Mean +/- sample standard deviation across complete paired runs:

| Task | Official LeWM | Paired random | Excess |
|---|---:|---:|---:|
| **PushT** | **87.00 +/- 1.00%** | 4.00 +/- 1.00% | **+83.00 pp** |
| **Cube** | **50.33 +/- 3.79%** | 15.67 +/- 6.03% | **+34.67 pp** |
| **Reacher** | **79.67 +/- 0.58%** | 7.33 +/- 2.08% | **+72.33 pp** |
| **TwoRoom** | **83.00 +/- 5.29%** | 6.67 +/- 1.15% | **+76.33 pp** |

### Strict: seeds 0, 1, and 42

Mean +/- sample standard deviation across complete paired runs:

| Task | Official LeWM | Paired random | Mean excess |
|---|---:|---:|---:|
| **PushT** | **70.33 +/- 5.03%** | 5.00 +/- 1.73% | **+65.33 pp** |
| **Cube** | **22.00 +/- 4.36%** | 6.00 +/- 2.65% | **+16.00 pp** |
| **Reacher** | **87.00 +/- 1.00%** | 8.00 +/- 6.24% | **+79.00 pp** |
| **TwoRoom** | **51.33 +/- 3.21%** | 1.67 +/- 2.89% | **+49.67 pp** |

The JSON files in [`results/v1.0.0/runs/`](results/v1.0.0/runs/) are the source of truth.
They include all episode outcomes, manifest hashes, criteria, solver settings,
environment fingerprints, checkpoint hashes, and topology diagnostics.

## Task guides

### 01. PushT

<p align="center"><img src="assets/v1.0.0/pusht.gif" width="900" alt="PushT v1.0.0 object-pose trace"></p>

Moderate preserves the complete pusher-plus-block goal state. Strict asks the
task-semantic question: is the T itself placed correctly? A full-image latent
cost can therefore differ from Strict completion, and methods should disclose
their planning target. [Read the PushT guide](docs/tasks/PUSHT.md). [Push-T Pro](docs/V1_EVALUATION.md#push-t-pro) is available as an optional, separately graded track.

### 02. Cube

<p align="center"><img src="assets/v1.0.0/cube.gif" width="900" alt="Cube v1.0.0 position and symmetry-aware pose trace"></p>

Moderate follows OGBench's 4 cm cube-position task. Strict adds a 3 cm position
gate and 15 degree orientation modulo all 24 proper cube rotations. Neither
mode scores terminal robot pose. [Read the Cube guide](docs/tasks/CUBE.md).

### 03. Reacher

<p align="center"><img src="assets/v1.0.0/reacher.gif" width="900" alt="Reacher v1.0.0 joint-topology and endpoint trace"></p>

Moderate repairs the shoulder/wrist topology while preserving joint matching.
Strict scores the physical fingertip endpoint for two consecutive steps.
Both modes disable the environment's own task termination throughout rollout,
including after reset and recompilation, so only the declared CLEAR predicate
can terminate scoring.
[Read the Reacher guide](docs/tasks/REACHER.md).

### 04. TwoRoom

<p align="center"><img src="assets/v1.0.0/tworoom.gif" width="900" alt="TwoRoom v1.0.0 swept-disk route trace"></p>

Both modes reject polluted source windows and execute corrected swept-disk
physics. Strict additionally requires a legal room crossing, goal-side arrival,
and an 8 px endpoint. [Read the TwoRoom guide](docs/tasks/TWOROOM.md).

## Quick start

```bash
git clone --recurse-submodules https://github.com/DavidSunok/CLEAR-LeWM.git
cd CLEAR-LeWM
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,lewm]'
python scripts/prepare_official_checkpoints.py --cache-dir "$STABLEWM_HOME"
```

Place the four [HDF5 files](DATA_SPEC.md#canonical-four-task-snapshots) under `$STABLEWM_HOME/datasets/`. Evaluate the identical Strict pair set with random and official LeWM:

```bash
clear-lewm evaluate \
  --manifest manifests/v0.9/tworoom/strict-seed42-n100.json \
  --policy random --cache-dir "$STABLEWM_HOME" \
  --dataset-path "$STABLEWM_HOME/datasets/tworoom.hdf5" \
  --solver-batch-size 1 \
  --output results/tworoom-v1-strict-random.json

clear-lewm evaluate \
  --manifest manifests/v0.9/tworoom/strict-seed42-n100.json \
  --policy official/tworoom/weights.pt --policy-label official-lewm \
  --cache-dir "$STABLEWM_HOME" \
  --dataset-path "$STABLEWM_HOME/datasets/tworoom.hdf5" \
  --num-samples 300 --n-steps 30 --topk 30 \
  --solver-batch-size 1 --strict-checkpoint \
  --random-results results/tworoom-v1-strict-random.json \
  --output results/tworoom-v1-strict-lewm.json
```

All 372 runs use full-file normalization. Pass `--normalization-episodes train-episodes.json` to fit the scalers on selected episodes and record their digest.

Canonical LeWM, DINOv2 and GCBC runs use pure CEM with `--actor-warmstart off`; no
alternative inference contract is mixed into the reference table.

The upstream LeWM Adam planner can be selected explicitly with
`--planner adam`. CLEAR applies a narrow compatibility adapter for
`stable-worldmodel==0.1.0`: a full-horizon initialization is moved to the
solver device before CUDA sample noise is added. Omitting `--planner` preserves
the canonical CEM default. Alternative planners are experimental/non-reference
profiles for robustness studies, not canonical v1.0.0 reference runs.

`--planner dinowm-gd` applies DINO-WM's **optimizer profile to LeWM visual
latents**: random-normal initialization, 1,000 manual SGD updates at learning
rate 1, Gaussian action noise 0.003, and terminal visual-latent MSE with mean
reduction. It does not reproduce the DINO-WM model: the adapter has neither the
DINO encoder contract nor DINO-WM's proprioceptive objective. Actor-prior
initialization is unsupported; an explicit `--actor-warmstart on` is rejected.
The default `auto` setting resolves to `off` for this planner. Use `--n-steps`
for shorter diagnostic runs. Result JSON records the initialization, source
revision, model scope, finite-value checks, and aggregate solver runtime. No
performance advantage is claimed.

For Reacher, `--policy privileged-braking` runs a labelled privileged-state
reference: a braking controller that reads the true joint state. It is an upper
reference, not a method, and its results cannot be submitted. With
`--policy random`, `--random-draws 30` adds 29 random draws on the same pairs to
the paired run and records their mean success rate as the random floor. A model
run reports its excess over that floor when its `--random-results` file has one.
See [reference policies](EVALUATION_SPEC.md#reference-policies-and-the-random-floor).

```bash
clear-lewm evaluate \
  --manifest manifests/v0.9/reacher/strict-seed42-n100.json \
  --policy privileged-braking --cache-dir "$STABLEWM_HOME" \
  --dataset-path "$STABLEWM_HOME/datasets/dmc/reacher_random.hdf5" \
  --output results/reacher-v1-strict-braking.json

clear-lewm evaluate \
  --manifest manifests/v0.9/reacher/strict-seed42-n100.json \
  --policy random --random-draws 30 --cache-dir "$STABLEWM_HOME" \
  --dataset-path "$STABLEWM_HOME/datasets/dmc/reacher_random.hdf5" \
  --output results/reacher-v1-strict-random-floor.json
```

## Audited FAST training I/O

FAST is an optional derived reader, not a new dataset. It decodes once into
verified row-major memory maps while preserving complete action chunks and
episode boundaries.

| Training input | Source samples/s | FAST samples/s | Paired speedup |
|---|---:|---:|---:|
| PushT / HDF5 | 290.7 | 4999.5 | **16.85x** |
| Cube / HDF5 | 119.5 | 4426.5 | **37.72x** |
| Reacher / HDF5 | 143.0 | 4362.1 | **30.77x** |
| TwoRoom / HDF5 | 279.2 | 4291.4 | **15.15x** |

The four-task geometric-mean loader speedup is **23.33x**. These figures
exclude conversion and model compute. See [`PERFORMANCE.md`](PERFORMANCE.md).

## Reproducibility contract

Every matched comparison must share the manifest, dataset fingerprint,
environment, policy seed, control budget, solver budget, solver batch size,
and protocol mode. MuJoCo, Pymunk, dm-control, Gymnasium, PyTorch, CUDA, cuDNN,
task source, checkpoint source, and evaluator source are fingerprinted.

The pinned official source revisions and hashes are in
[`checkpoints/official-v0.5.json`](checkpoints/official-v0.5.json). Binary
weights and datasets remain outside ordinary Git.

## Community results

Public methods may submit auditable Moderate and/or Strict result bundles.
CI verifies structure, canonical manifest hashes, trace arithmetic, provenance,
and topology. It does not imply independent reproduction or endorsement.

### Independently rerun v1.0.0 checkpoints

This table compares **published models with their stated inference methods** on the same RTX 4090 CLEAR v1.0.0 Moderate/Strict manifests. Official LeWM, DINOv2 No-Proprio LeWM and GCBC Joint LeWM use pure CEM `300 x 30`. The [public SADL+INTACT checkpoints](https://huggingface.co/DavidSunok/SADL/tree/d44b6a05eeebe8e6c3440f038cb549b058c8c156/checkpoints/intact) use Direct action prediction or actor-guided **Guarded A `128 x 3`**. Each evaluation seed (0, 1, 42) contributes 100 episodes. SADL+INTACT averages those evaluations for each training seed (3072, 3073, 3074).

All entries are success rates (%). The macro is an equal-weight four-task mean, shown only for models with all four tasks. SADL+INTACT reports +/- one sample standard deviation across its three training-seed macro means. DINOv2 and GCBC do not have released Reacher checkpoints.

| Public checkpoint | Inference | Mode | PushT | Cube | Reacher | TwoRoom | Four-task macro |
|---|---|---|---:|---:|---:|---:|---:|
| Official LeWM | CEM 300 x 30 | Moderate | 87.00 | 50.33 | 79.67 | 83.00 | 75.00 |
|  |  | Strict | 70.33 | 22.00 | 87.00 | 51.33 | 57.67 |
| DINOv2 No-Proprio LeWM | CEM 300 x 30 | Moderate | 7.33 | 44.67 | - | 43.67 | - |
|  |  | Strict | 8.67 | 13.00 | - | 25.67 | - |
| GCBC Joint LeWM | CEM 300 x 30 | Moderate | 5.33 | 17.67 | - | 16.00 | - |
|  |  | Strict | 7.33 | 3.67 | - | 6.67 | - |
| [SADL+INTACT, task-specific E1](https://huggingface.co/DavidSunok/SADL/tree/d44b6a05eeebe8e6c3440f038cb549b058c8c156/checkpoints/intact/single_task) | Direct | Moderate | 86.44 | 100.00 | 97.33 | 99.11 | **95.72 +/- 0.67** |
|  |  | Strict | 76.00 | 86.44 | 98.44 | 95.22 | **89.03 +/- 0.63** |
|  | Guarded A 128 x 3 | Moderate | 90.44 | 99.44 | 94.00 | 98.33 | **95.56 +/- 1.08** |
|  |  | Strict | 77.44 | 85.33 | 96.56 | 98.33 | **89.42 +/- 0.95** |
| [SADL+INTACT, joint E1](https://huggingface.co/DavidSunok/SADL/tree/d44b6a05eeebe8e6c3440f038cb549b058c8c156/checkpoints/intact/four_task) | Direct | Moderate | 86.00 | 100.00 | 96.33 | 99.33 | **95.42 +/- 0.46** |
|  |  | Strict | 73.89 | 86.33 | 98.11 | 95.33 | **88.42 +/- 0.98** |
|  | Guarded A 128 x 3 | Moderate | 87.67 | 99.22 | 91.00 | 99.67 | **94.39 +/- 0.59** |
|  |  | Strict | 73.56 | 85.22 | 94.89 | 98.67 | **88.08 +/- 0.73** |

Direct predicts five actions with the checkpoint-matched actor and uses only causal action history. Per-task variation, seed statistics and episode traces are in [the v1.0.0 evaluation record](results/v1.0.0/README.md). The earlier INTACT checkpoint families are archived with [their v0.8 results](results/v0.8/intact-inference.md).

### Historical v0.5 submissions

<!-- community-leaderboard:start -->

Canonical community entries use policy seed 42 and 100 episodes per
task/mode. Values are **model / paired random (excess)**. CI validates
the bundle structure, canonical manifests, trace arithmetic, provenance,
and topology; the verification label states whether execution was
independently reproduced.

| Method | Task | Moderate | Strict | Verification |
|---|---|---:|---:|---|
| [DINOv2 No-Proprio LeWM](submissions/zerotul782231/dinov2-no-proprio-lewm-141dc536/METHOD_CARD.md) | PushT | 8% / 3% (+5 pp) | 7% / 7% (0 pp) | self-reported; [@zerotul782231](https://github.com/zerotul782231) |
|  | Cube | 43% / 15% (+28 pp) | 17% / 8% (+9 pp) |  |
|  | Reacher | - | - |  |
|  | TwoRoom | 55% / 6% (+49 pp) | 26% / 0% (+26 pp) |  |
| [GCBC Joint LeWM](submissions/zerotul782231/gcbc-joint-lewm-141dc536/METHOD_CARD.md) | PushT | 9% / 3% (+6 pp) | 9% / 7% (+2 pp) | self-reported; [@zerotul782231](https://github.com/zerotul782231) |
|  | Cube | 16% / 15% (+1 pp) | 3% / 8% (-5 pp) |  |
|  | Reacher | - | - |  |
|  | TwoRoom | 15% / 6% (+9 pp) | 9% / 0% (+9 pp) |  |

A dash means that task/mode was not submitted. Supplementary evidence
that does not match the canonical manifest/seed contract remains in each
method card and is not mixed into this table.

<!-- community-leaderboard:end -->

[Read the submission guide](docs/SUBMITTING_RESULTS.md).

## Repository map

| Path | Purpose |
|---|---|
| [`clear_lewm/`](clear_lewm) | evaluator, manifests, task metrics, topology, submissions |
| [`manifests/v0.9/`](manifests/v0.9) | canonical Moderate/Strict manifests |
| [`results/v1.0.0/`](results/v1.0.0) | audited RTX 4090 reference and related-checkpoint results |
| [`results/v0.5/`](results/v0.5) | immutable historical H200 archive |
| [`submissions/leaderboard.json`](submissions/leaderboard.json) | generated community-result registry |
| [`docs/tasks/`](docs/tasks) | task objectives, gates, and reproduction commands |
| [`scripts/build_v1_media.py`](scripts/build_v1_media.py) | synchronized GIF and 1080p overview generator |
| [`tests/`](tests) | protocol, manifest, runtime, result, and submission regressions |

## Citation

If you find CLEAR-LeWM useful, please consider citing our
[INTACT paper](https://arxiv.org/abs/2607.26056):

```bibtex
@misc{sun2026intact,
  title         = {INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models},
  author        = {Sun, Junhan and Zhao, Hao and Zhang, Guofeng},
  year          = {2026},
  eprint        = {2607.26056},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.26056}
}
```

## License and attribution

CLEAR-LeWM is MIT licensed. Upstream LeWM, stable-worldmodel, OGBench, DMC,
Pymunk, MuJoCo, PLDM, and DINO-WM components remain under their own licenses
and attribution requirements.
