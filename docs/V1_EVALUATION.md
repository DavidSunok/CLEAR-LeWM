# CLEAR-LeWM v1.0.0 reference evaluation

Use the archived v0.9 protocol fields, causal history and 24 fixed manifests in
`manifests/v0.9/`. The evaluator reports `benchmark_version=v1.0.0` and records its source digest. Keep the v0.8 and v0.9 results under their original
version labels.

## Default comparison

Use PushT, Cube, Reacher and TwoRoom, Moderate and Strict, evaluation seeds
0, 1 and 42, and 100 pairs per manifest. Use batch size 1 and RTX 4090 for the
reference search runs. Store the four HDF5 files at the [release cache paths](../DATA_SPEC.md#canonical-four-task-snapshots). Original run records and frozen manifests retain their recorded filenames and checksums. The evaluator verifies the input against the manifest fingerprint. Fit the default normalizers over the full evaluation file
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

SADL release weights, per-task action statistics and checksums are available in
[DavidSunok/SADL at d44b6a0](https://huggingface.co/DavidSunok/SADL/tree/d44b6a05eeebe8e6c3440f038cb549b058c8c156).
The 24 task exports were checked against the pinned Hugging Face digests. Fixed inputs produced identical five-step actions through the public YAML and CLEAR loaders for the seed-3072 Cube joint and task-specific checkpoints. The full-file fit was recorded for every reference run. See the [run inventory and complete results](../results/v1.0.0/README.md).

The joint and single-task evaluations use the public [SADL runtime at 45dc31a](https://github.com/zju3dv/SADL/tree/45dc31a0c7019231932fe28dce28d49037a8cdda) and the [frozen solver profiles](../results/v1.0.0/solvers). Both use one causal block of five executed primitive actions, target mode `query` and conditioning source `goal`. Direct uses the actor alone. Guarded A uses actor warm-start, 128 candidates, three search iterations and top-k 16.

## Reproduce a joint Direct result

The following example uses TwoRoom Strict, training seed 3072 and evaluation seed 0. Set `STABLEWM_HOME` to your cache with the verified dataset at `datasets/tworoom.hdf5`. With the Hugging Face CLI installed, download one export and translate its YAML config to the JSON format expected by the stable-worldmodel loader.

```bash
git clone https://github.com/zju3dv/SADL.git
git -C SADL checkout 45dc31a0c7019231932fe28dce28d49037a8cdda
export SADL_SRC="$PWD/SADL/src/model"
export POLICY_DIR="intact/four_task/seed3072/tworoom"
hf download DavidSunok/SADL --revision d44b6a05eeebe8e6c3440f038cb549b058c8c156 \
  --include "checkpoints/$POLICY_DIR/*" --local-dir "$STABLEWM_HOME"

python - <<'PY'
import hashlib, json, os
from pathlib import Path
from omegaconf import OmegaConf

folder = Path(os.environ["STABLEWM_HOME"]) / "checkpoints" / os.environ["POLICY_DIR"]
source = next(x for x in json.loads(Path("results/v1.0.0/sadl-weight-identities.json").read_text())
              if x["path"] == "checkpoints/" + os.environ["POLICY_DIR"] + "/weights_epoch_1.pt")
assert hashlib.sha256((folder / "weights_epoch_1.pt").read_bytes()).hexdigest() == source["sha256"]
(folder / "config.json").write_text(json.dumps(OmegaConf.to_container(OmegaConf.load(folder / "config.yaml"), resolve=True)))
(folder / "source.json").write_text(json.dumps(source))
PY

INVERSE_QUERY_CONDITION_SOURCE=goal INVERSE_DIRECT_TARGET_MODE=query \
clear-lewm evaluate --manifest manifests/v0.9/tworoom/strict-seed0-n100.json \
  --dataset-path "$STABLEWM_HOME/datasets/tworoom.hdf5" --cache-dir "$STABLEWM_HOME" --policy-seed 0 \
  --policy "$POLICY_DIR/weights_epoch_1.pt" --policy-label intact-four_task-3072-direct \
  --runtime-dir "$SADL_SRC" --strict-checkpoint --history-blocks 1 --history-block-size 5 \
  --actor-warmstart on --inference-mode direct --solver-spec results/v1.0.0/solvers/direct.json \
  --solver-batch-size 1 --cpu-threads 1 --random-results results/v1.0.0/runs/random-tworoom-strict-0.json \
  --output tworoom-strict-direct-seed0.json
```

To reproduce Guarded A on the same manifest, use the `guarded_a.json` profile, `--inference-mode cem`, the corresponding policy label and a distinct output filename.

## Push-T Pro

<p align="center"><img src="../assets/pusht_pro/goals.gif" width="720" alt="Goals of 500 evaluation tasks each. In Push-T they bunch up in the centre and 91% have a near-copy in another training episode. In Push-T Pro they cover the whole table and none do."></p>

Push-T Pro, contributed by [Haddy Alchaer (@halcdev) in PR #10](https://github.com/DavidSunok/CLEAR-LeWM/pull/10) as part of
[JEPA Dojo](https://github.com/halcdev/jepa-dojo) and described in
[this article](https://haddyalchaer.com/pusht-pro), draws every start and goal
uniformly over the whole table and ships goal-free play as its training data.
It runs on its own simulator and grader, so its numbers are reported separately
from the PushT columns above. The `pusht-pro` extra installs it, pinned to an
upstream commit and unchanged.

```bash
pip install -e '.[pusht-pro]'
python -m jepa_dojo.pusht_pro.play --out play.pt
python -m jepa_dojo.pusht_pro.grade --policy jepa_dojo.pusht_pro.policies.random_moves --split dev
```

The rules, policy interface and baselines are in the
[Push-T Pro README](https://github.com/halcdev/jepa-dojo/blob/main/jepa_dojo/pusht_pro/README.md).
