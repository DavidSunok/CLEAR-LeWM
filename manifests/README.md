# Evaluation manifests

The v1.0.0 reference evaluation uses the 24 frozen [v0.9 manifests](v0.9/README.md). Each file fixes the start–goal pairs, dataset fingerprint and scoring contract for one task, mode and evaluation seed. [v1.0.0 results](../results/v1.0.0/README.md)

## Historical manifests

The v0.5 suite uses the following paths.

```text
manifests/v0.5/{pusht,cube,reacher,tworoom}/\
  {moderate,strict}-seed{0,1,42}-n100.json
```

Moderate is the minimally corrected LeWM-compatible protocol. Strict is the
tighter task-semantic protocol. Every JSON embeds the complete protocol,
dataset fingerprint, fixed pair IDs, policy seed, and selection statistics.

The unversioned task directories and `results/reference/` preserve earlier
compatibility artifacts. Prior suites remain available from their Git release
tags; they are not part of the v0.5 result table.
