# CLEAR-LeWM v1.0.0 results

372 RTX 4090 runs, 37,200 evaluations. Each manifest contains 100 start–goal pairs. Reference checkpoints average evaluation seeds 0, 1 and 42. SADL+INTACT first averages those three evaluations for each training seed, then averages training seeds 3072, 3073 and 3074. DINOv2 and GCBC have published checkpoints for three tasks. Each cell below reports the mean success rate (%) ± sample standard deviation in percentage points. The deviation is across evaluation seeds for a reference checkpoint and across training-seed means for SADL+INTACT.

## Moderate

| Model and controller | PushT | Cube | Reacher | TwoRoom |
|---|---:|---:|---:|---:|
| Official LeWM · CEM | 87.00 ± 1.00 | 50.33 ± 3.79 | 79.67 ± 0.58 | 83.00 ± 5.29 |
| Paired random | 4.00 ± 1.00 | 15.67 ± 6.03 | 7.33 ± 2.08 | 6.67 ± 1.15 |
| DINOv2 No-Proprio · CEM | 7.33 ± 4.04 | 44.67 ± 2.52 | — | 43.67 ± 8.96 |
| GCBC Joint · CEM | 5.33 ± 3.51 | 17.67 ± 6.43 | — | 16.00 ± 3.00 |
| Joint SADL+INTACT · Direct | 86.00 ± 0.58 | 100.00 ± 0.00 | 96.33 ± 1.45 | 99.33 ± 0.33 |
| Joint SADL+INTACT · Guarded A | 87.67 ± 1.53 | 99.22 ± 0.19 | 91.00 ± 1.00 | 99.67 ± 0.00 |
| Single-task SADL+INTACT · Direct | 86.44 ± 1.02 | 100.00 ± 0.00 | 97.33 ± 2.03 | 99.11 ± 0.96 |
| Single-task SADL+INTACT · Guarded A | 90.44 ± 0.38 | 99.44 ± 0.51 | 94.00 ± 3.48 | 98.33 ± 1.76 |

## Strict

| Model and controller | PushT | Cube | Reacher | TwoRoom |
|---|---:|---:|---:|---:|
| Official LeWM · CEM | 70.33 ± 5.03 | 22.00 ± 4.36 | 87.00 ± 1.00 | 51.33 ± 3.21 |
| Paired random | 5.00 ± 1.73 | 6.00 ± 2.65 | 8.00 ± 6.24 | 1.67 ± 2.89 |
| DINOv2 No-Proprio · CEM | 8.67 ± 1.53 | 13.00 ± 3.00 | — | 25.67 ± 2.08 |
| GCBC Joint · CEM | 7.33 ± 1.53 | 3.67 ± 2.08 | — | 6.67 ± 1.15 |
| Joint SADL+INTACT · Direct | 73.89 ± 1.68 | 86.33 ± 0.33 | 98.11 ± 0.77 | 95.33 ± 1.20 |
| Joint SADL+INTACT · Guarded A | 73.56 ± 2.55 | 85.22 ± 0.69 | 94.89 ± 0.38 | 98.67 ± 0.88 |
| Single-task SADL+INTACT · Direct | 76.00 ± 1.15 | 86.44 ± 0.51 | 98.44 ± 0.19 | 95.22 ± 1.68 |
| Single-task SADL+INTACT · Guarded A | 77.44 ± 2.59 | 85.33 ± 1.00 | 96.56 ± 1.95 | 98.33 ± 1.45 |

[Per-seed statistics](summary.json) · [Run inventory](matrix.json) · [Run records](runs/) · [SHA-256 checksums](SHA256SUMS) · [Evaluation protocol](../../docs/V1_EVALUATION.md)

The evaluator commit is `54c6e6cd96a74f99d06d744e1b843e2bf1ea9572`. Shared records omit host identifiers and machine-local paths from the process metadata and express imported source names relative to the evaluation workspace. Episode outcomes, environment fingerprints, policy and checkpoint records are retained.
