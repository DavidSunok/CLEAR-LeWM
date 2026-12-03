# Notices and attribution

CLEAR-LeWM is an independent evaluation project. It is not an official release
of the LeWorldModel authors or the stable-worldmodel authors.

The `third_party/le-wm` Git submodule points to the public LeWorldModel
repository at commit `8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`:

- Copyright (c) 2026 Lucas Maes
- Licensed under the MIT License
- Upstream: https://github.com/lucas-maes/le-wm

LeWorldModel uses stable-worldmodel for environments, policies, solvers, and
dataset-driven evaluation:

- Upstream: https://github.com/galilai-group/stable-worldmodel

The optional `pusht-pro` extra installs Push-T Pro from the public JEPA Dojo
repository at a pinned commit:

- Copyright (c) 2026 Haddy Alchaer
- Licensed under the MIT License
- Upstream: https://github.com/halcdev/jepa-dojo
- Article: [Push-T can't tell whether a JEPA world model learned physics or
  memorized demos](https://haddyalchaer.com/pusht-pro)

The protocol implementation under `clear_lewm/` is original CLEAR-LeWM code.
Any upstream source remains governed by its own license and copyright notice.
