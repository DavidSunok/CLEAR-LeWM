# Cube evaluation guide

> **Moderate follows OGBench's cube-position task. Strict requires precise cube
> position and symmetry-aware orientation. Neither mode scores robot pose.**

[Back to the task contracts](../../README.md#two-auditable-modes) | [v1.0.0 evaluation](../V1_EVALUATION.md) | [Task specification](../../EVALUATION_SPEC_V08.md)

## Why the cube is the target

Cube is an OGBench goal-conditioned manipulation task. The robot and gripper
are tools; their terminal configuration is not part of task completion. The
external evaluator reads the cube pose after physical MuJoCo steps while the
policy receives only its declared observations and goal image.

## Gates

| Gate | v1.0.0 Moderate | v1.0.0 Strict |
|---|---|---|
| Cube center | distance `<= 0.04 m` | distance `<= 0.03 m` |
| Cube orientation | not scored | `<= 15 deg` over 24 equivalent cube rotations |
| Robot/gripper pose | not scored | not scored |
| Temporal rule | first hit | hold 3 steps |

Moderate minimally preserves the released OGBench success predicate after
removing initially solved pairs. Strict evaluates fine object placement. Raw
quaternion distance is not used because it would separate physically
equivalent cube rotations.

## Official reference

- Moderate seeds 0/1/42: official LeWM **46/52/53%**; random **10/22/15%**.
- Strict seeds 0/1/42: official LeWM **20/27/19%**; random **3/7/8%**.

## Reproduce

```bash
clear-lewm evaluate \
  --manifest manifests/v0.9/cube/strict-seed42-n100.json \
  --policy official/cube/weights.pt --policy-label official-lewm \
  --cache-dir "$STABLEWM_HOME" \
  --dataset-path "$STABLEWM_HOME/datasets/ogbench/cube_single_expert.hdf5" \
  --solver-spec results/v1.0.0/solvers/cem.json --actor-warmstart off \
  --solver-batch-size 1 --strict-checkpoint \
  --random-results results/v1.0.0/runs/random-cube-strict-42.json \
  --output results/cube-v1-strict.json
```
