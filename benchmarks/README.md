# Performance records

These machine-readable records support the measurements in
[`PERFORMANCE.md`](../PERFORMANCE.md).

- `fast_{audit,loader}_pusht_hdf5.json`: v1.0.0 PushT equivalence audit and paired HDF5/FAST throughput.
- `fast_{audit,loader}_{cube,reacher,tworoom}_20260723.json`: HDF5 equivalence audits and paired throughput on the same H200-2 host.
- The dated July PushT JSON files preserve the historical v0.8 measurements.

- `cem_batch_pusht_20260721.json`: official and throughput-mode CEM batch sweep.
- `cem_batch_four_task_20260722.json`: fixed-pair four-task batch-1/batch-16
  trajectory-equivalence audit for a LeWM-compatible custom checkpoint.

FAST records are training-input audits, not evaluation results. Only the CEM
batch-1 row is reference-equivalent. Performance records are not part of
`results/reference/` and must not be used to replace protocol SR tables.
