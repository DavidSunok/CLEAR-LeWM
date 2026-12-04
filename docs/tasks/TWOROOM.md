# TwoRoom evaluation guide

> **Moderate repairs the rewritten environment while preserving endpoint
> success. Strict additionally requires a precise, legal cross-room route.**

[Back to the task contracts](../../README.md#two-auditable-modes) | [v1.0.0 evaluation](../V1_EVALUATION.md) | [Task specification](../../EVALUATION_SPEC_V08.md)

## What Moderate repairs

The PLDM/DINO-WM TwoRoom task places start and goal in opposite rooms. The
released LeWM/stable-worldmodel rewrite checks collision at the requested
endpoint, which can admit a segment through a solid wall or a radius-7 disk
clipping a doorway. v0.5 continuously sweeps the full disk along every move.

The released offline dataset also contains transitions produced by the faulty
rewrite. A pair is eligible only when all 25 transitions in its source window
are legal under corrected geometry. This is a data-quality gate; evaluation
still executes only the tested policy's actions.

## Gates

| Gate | v1.0.0 Moderate | v1.0.0 Strict |
|---|---|---|
| Pair | cross-room, clear endpoints, 25/25 clean source transitions | same |
| Runtime physics | continuous swept disk with full-radius doorway clearance | same |
| Endpoint | distance `< 16 px` | distance `< 8 px` |
| Route | recorded diagnostic | `route_valid=true` and at least one legal crossing |
| Goal side | implied by endpoint in most cases | explicitly required |
| Temporal rule | first hit | first hit after all gates pass |

`route_valid=true` means no executed segment crosses solid wall geometry. A
valid room crossing is counted only when the complete disk moves through a
doorway from one room side to the other. Strict also verifies that the final
agent lies on the goal side of the wall.

## Canonical dataset audit

The released dataset has 670,809 valid `+25` pairs. After Moderate filters,
8,294 pairs from 1,415 episodes remain; Strict retains 8,325 pairs from 1,421
episodes because its tighter endpoint rule marks fewer starts as pre-solved.

## Official reference

- Moderate seeds 0/1/42: official LeWM **89/81/79%**; random **8/6/6%**.
- Strict seeds 0/1/42: official LeWM **50/55/49%**; random **5/0/0%**.
- All checked-in Strict rollouts report zero invalid routes.

## Reproduce

```bash
clear-lewm evaluate \
  --manifest manifests/v0.9/tworoom/strict-seed42-n100.json \
  --policy official/tworoom/weights.pt --policy-label official-lewm \
  --cache-dir "$STABLEWM_HOME" \
  --dataset-path "$STABLEWM_HOME/datasets/tworoom.hdf5" \
  --solver-spec results/v1.0.0/solvers/cem.json --actor-warmstart off \
  --solver-batch-size 1 --strict-checkpoint \
  --random-results results/v1.0.0/runs/random-tworoom-strict-42.json \
  --output results/tworoom-v1-strict.json
```
