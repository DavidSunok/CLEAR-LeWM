# CLEAR-LeWM Data Specification v0.5

CLEAR-LeWM v1.0.0 reads the four canonical HDF5 snapshots directly. Place them in
the following locations relative to `$STABLEWM_HOME/datasets/`.

## Canonical four-task snapshots

| Task | HDF5 file | Rows | Episodes |
|---|---|---:|---:|
| PushT | `pusht_expert_train.hdf5` | 2,336,736 | 18,685 |
| Cube | `ogbench/cube_single_expert.hdf5` | 2,010,000 | 10,000 |
| Reacher | `dmc/reacher_random.hdf5` | 2,010,000 | 10,000 |
| TwoRoom | `tworoom.hdf5` | 920,809 | 10,000 |

These files supply the inputs to evaluation, manifest generation and FAST
conversion. An existing canonical HDF5 snapshot can be linked under its release
filename without copying or re-encoding it. The frozen manifests identify the
snapshot by fingerprint and retain the original row and episode coordinates.

## Format-equivalence contract

A derived format may replace the canonical reader for training only when an
audit verifies all of the following:

1. identical episode counts, episode lengths, and episode offsets;
2. identical sample and clip counts for the declared `num_steps` and
   `frameskip`;
3. identical action ordering and action-chunk reshape semantics;
4. identical non-image columns, or declared numeric tolerances caused only by
   serialization precision;
5. decoded image tensors compared on fixed boundary rows and a seeded random
   sample, with mean absolute error and maximum error reported;
6. transforms run before action chunks are reshaped, matching the LeWM dataset
   base-class contract;
7. normalization statistics computed from the same canonical full-data scope;
8. the source revision, conversion command, schema, and audit report retained.

## FAST memory-map reader

`clear_lewm.fast_dataset.FastMemmapDataset` is a derived I/O path, not a new
dataset. It stores already-decoded tensors in raw memory maps and preserves the
episode and clip semantics of the source reader. Four named profiles pin the
HDF5 source and training-input schema:

| Profile | Authoritative source | Numeric FAST columns |
|---|---|---|
| `pusht` | `pusht_expert_train.hdf5` | pixels, action, proprio, state |
| `cube` | `ogbench/cube_single_expert.hdf5` | pixels, action, observation, merged proprio |
| `reacher` | `dmc/reacher_random.hdf5` | pixels, action, observation |
| `tworoom` | `tworoom.hdf5` | pixels, action, proprio |

Convert, audit, and benchmark any profile with the same interface:

```bash
python scripts/preprocess_fast_dataset.py \
  --task pusht \
  --cache-dir "$STABLEWM_HOME" \
  --output "$STABLEWM_HOME/preprocessed/pusht"

python scripts/audit_fast_dataset.py \
  --task pusht \
  --cache-dir "$STABLEWM_HOME" \
  --fast-dir "$STABLEWM_HOME/preprocessed/pusht"

python scripts/benchmark_fast_dataset.py \
  --task pusht \
  --cache-dir "$STABLEWM_HOME" \
  --fast-dir "$STABLEWM_HOME/preprocessed/pusht"
```

Replace `pusht` with `cube`, `reacher`, or `tworoom` for the other training
inputs. The HDF5 equivalence audits check 258 fixed and seeded clips per task, full
episode metadata, and every non-image column. The checks cover Cube's 19-dimensional merged proprio
and complete unstrided action chunks. A FAST artifact is not eligible for a
reported run until this audit passes.

## Required training data record

Every reported model should retain, per task:

- canonical logical dataset name and immutable revision or fingerprint;
- physical reader (`hdf5` or `fast-memmap`);
- row count, episode count, `num_steps`, and `frameskip`;
- exact train/held-out episode IDs;
- normalization scope and statistics fingerprint;
- conversion and equivalence-audit report for derived formats.

Storage-format ablations must change only the reader. Model initialization,
batch order, optimizer steps, transforms, and evaluation manifest stay fixed.
