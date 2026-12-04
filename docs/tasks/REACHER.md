# Reacher evaluation guide

> **Moderate fixes the released joint-topology error. Strict evaluates the
> physical fingertip endpoint under a tighter, persistent gate.**

[Back to the task contracts](../../README.md#two-auditable-modes) | [v1.0.0 evaluation](../V1_EVALUATION.md) | [Task specification](../../EVALUATION_SPEC_V08.md)

> **v0.8 runtime correction:** when CLEAR owns the Reacher success predicate,
> it also disables the underlying dm-control task termination. This prevents
> an inner `LAST -> auto-reset` transition before the outer action is scored.
> The gate is restored after both `reset()` and `compile_model()`.

## Moderate: preserve the joint target

The shoulder is an unbounded hinge and uses shortest periodic error:

```text
e_shoulder = abs(atan2(sin(q-q_goal), cos(q-q_goal)))
```

The wrist is physically bounded and uses `abs(q-q_goal)`. Wrapping both joints
can incorrectly make distant wrist states appear close. Moderate succeeds on
the first step where `max(e_shoulder, e_wrist) < 0.05 rad`.

## Strict: score the endpoint

Multiple joint configurations can realize the same task-relevant fingertip
location. Strict therefore computes the physical 2-D fingertip position
induced by the goal configuration, restores the rollout state, and evaluates
the actual fingertip after every policy step. Success requires endpoint
distance `<= 0.01 m` for 2 consecutive steps.

| Gate | v1.0.0 Moderate | v1.0.0 Strict |
|---|---|---|
| Target | goal joint configuration | physical fingertip endpoint |
| Threshold | max corrected joint error `< 0.05 rad` | endpoint distance `<= 0.01 m` |
| Temporal rule | first hit | hold 2 steps |

## Official reference

- Moderate seeds 0/1/42: official LeWM **79/80/80%**; random **5/8/9%**.
- Strict seeds 0/1/42: official LeWM **86/87/88%**; random **1/10/13%**.

## Reproduce

```bash
clear-lewm evaluate \
  --manifest manifests/v0.9/reacher/strict-seed42-n100.json \
  --policy official/reacher/weights.pt --policy-label official-lewm \
  --cache-dir "$STABLEWM_HOME" \
  --dataset-path "$STABLEWM_HOME/datasets/dmc/reacher_random.hdf5" \
  --solver-spec results/v1.0.0/solvers/cem.json --actor-warmstart off \
  --solver-batch-size 1 --strict-checkpoint \
  --random-results results/v1.0.0/runs/random-reacher-strict-42.json \
  --output results/reacher-v1-strict.json
```
