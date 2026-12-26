# RGB contact prediction and robust search v8

**Author**  黄梦如-中国重庆

**PushT only · v0.8 · external-data · self-reported requested**

This submission reports an entire hybrid controller. A learned contact model is one component. The scores do not measure the causal contribution of that component or the performance of a standalone neural policy.

## Data and training

[Gym PushT 0.1.8](https://pypi.org/project/gym-pusht/0.1.8/) (Apache-2.0) supplied the training simulator. A custom reset sampled T poses and put the pusher near predefined contact sites. Direction, depth and offset varied. Each of 2,048 probes (reset seeds 26000000–26002047) supplied two actions and three observations. The collector used simulator reset state and pusher position. Fitting used visually encoded changes, engineered local action features, mirrored examples and training seed 27. The evaluation HDF5 supplied no fitting examples.

A residual predictor with three hidden layers of width 128 and a trainable shared embedding map were fit for 3,000 updates of batch size 128. The combined neural parameter count is 42,720. A moving-average target and representation-distance regularization were used. The parameter count excludes perception, lookup tables, the hand-specified approximate dynamics and the planning code.

| Artifact | SHA-256 |
|---|---|
| Training corpus | `54e1bbe93c9008d24c1875953718d87275149c90dca14f663c3ddfa63106b6ac` |
| Derived training archive | `bd3458c5a35bb9087964656973844a92f0fc2775aec72247cb62f40c17afe5e7` |
| Runtime checkpoint | `827961d92b1104fe9bc453c9a35b82fe6b8ba670a43f8996134bb8cd2987baf5` |
| Local evaluation lock | `0c4852fa87f8bd2561484b6385cc42553a2b5e71211b2f0967010b3b0b08654e` |

## Inference and evaluation

The isolated CPU actor receives current and goal RGB images at step 0 and, if still active, step 25. It receives no simulator state, demonstration actions or rewards. It uses calibrated image processing, an explicit T shape, a contact library, approximate physics and adaptive trajectory search. Only the evaluator resets from the official dataset and checks success.

Each call emits up to 25 actions (five blocks of five). The overall limit is 50. The custom solver uses batch size 1, four initial trajectories, nine risk states, mutation batches 45/110/185, maximum iteration counts 4/8/11 and elite counts 6/12/18 with adaptive stopping. This is a different compute budget from pure CEM.

A custom host used stable-worldmodel 0.1.0 World.evaluate and the [CLEAR task predicate at the evaluated revision](https://github.com/DavidSunok/CLEAR-LeWM/tree/54c6e6cd96a74f99d06d744e1b843e2bf1ea9572). Both JSON files retain their original local preflight status, host and actor hashes, environment fingerprints and all episode outcomes. The result summaries consume one outcome per pair after applying the manifest-specific hold requirement. Seed 42, 100 pairs per mode. Different modes must not be pooled as 200 independent tests.

| Task | Hybrid | Paired random | Host evaluation elapsed |
|---|---:|---:|---:|
| PushT Moderate | 100/100 | 3/100 | 2.87 s |
| PushT Strict | 100/100 | 7/100 | 3.52 s |

## Reproduction boundary

The public repository revision identifies the method description and outcome records only. The implementation, checkpoint and training archives are private and are not redistributed. Only the submitted metadata, tests and registry changes are contributed under the repository's MIT terms. Public verification covers the record structure and arithmetic. An independent policy rerun requires the private implementation. The local entry points, with working directories normalized, are

```sh
python core/generate.py 0 1
python research/visbank/matched.py joint --sizes 2048 --seeds 27
cd challenge/official
PYTHONPATH=runtime_clear:site:provenance/clear python community_grade.py
```

The training command uses a prepared visual feature archive. The evaluation command requires the prepared locks, canonical data and custom actor. These commands document the private pipeline. From the root of a CLEAR checkout containing the result bundle the public check is

```sh
clear-lewm validate-submission submissions/h496669879/rgb-contact-v8-827961d9/submission.json
```

No score is claimed for other tasks, the maintained v1.0.0 matrix, or a matched training-data or inference-budget comparison.
