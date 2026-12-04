# PushT evaluation guide

> **Moderate preserves LeWM's full goal-state predicate. Strict scores only the
> T block under a tighter pose gate.**

[Back to the task contracts](../../README.md#two-auditable-modes) | [v1.0.0 evaluation](../V1_EVALUATION.md) | [Task specification](../../EVALUATION_SPEC_V08.md)

## Task and evaluation flow

The policy receives a future RGB goal and controls the Pymunk environment from
a recorded start. CLEAR-LeWM never replays expert actions. After each policy
step, the external evaluator reads pusher and T-block state only to decide
success.

1. Select `goal = start + 25` from the same episode.
2. Remove the pair if its start already satisfies the selected mode.
3. Reset to the start and provide the future RGB goal.
4. Execute the evaluated policy for at most 50 steps.
5. Apply the selected gate below.

## Gates

| Gate | v1.0.0 Moderate | v1.0.0 Strict |
|---|---|---|
| Position state | pusher + T block, `||state[:4]-goal[:4]|| < 20 px` | T block only, `< 10 px` |
| T orientation | shortest wrapped error `< 20 deg` | shortest wrapped error `< 10 deg` |
| Temporal rule | first hit | hold 3 steps |
| Extra displacement | none | none |

Moderate stays aligned with the released five-dimensional state predicate and
with LeWM's full-goal-image latent-MSE planner. Strict deliberately changes the
success semantics: once the T is correctly placed, the final pusher position
is task-irrelevant.

This distinction matters because a full-image latent cost may still penalize a
successful Strict state when the pusher differs from the goal image. CLEAR-LeWM
is the external completion evaluator; it does not silently change a method's
planning cost. Authors should disclose whether their cost is full-image,
object-masked, or task-aware.

## Official reference

- Moderate seeds 0/1/42: official LeWM **88/87/86%**; random **4/5/3%**.
- Strict seeds 0/1/42: official LeWM **65/75/71%**; random **4/4/7%**.

## Reproduce

```bash
clear-lewm evaluate \
  --manifest manifests/v0.9/pusht/strict-seed42-n100.json \
  --policy official/pusht/weights.pt --policy-label official-lewm \
  --cache-dir "$STABLEWM_HOME" \
  --dataset-path "$STABLEWM_HOME/datasets/pusht_expert_train.hdf5" \
  --solver-spec results/v1.0.0/solvers/cem.json --actor-warmstart off \
  --solver-batch-size 1 --strict-checkpoint \
  --random-results results/v1.0.0/runs/random-pusht-strict-42.json \
  --output results/pusht-v1-strict.json
```
