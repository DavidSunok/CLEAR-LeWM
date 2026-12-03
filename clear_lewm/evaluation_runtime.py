"""CLEAR-LeWM v0.9 additions (eval_rule_20261021), used by runner.evaluate_manifest.

v0.9 = public v0.8.0 (e8292bb) plus:
  * causal action history as the only history mode (causal_history_20261021, rule (a)):
    a model declares K = history_blocks * history_block_size previous primitive actions;
    models without history never receive the dataset's row-t action (NaN placeholder);
  * planner specs as data (--solver-spec), batch size 1; the private INTACT_GUARDED_CEM
    switch is rejected (Guarded A is the data spec "guarded_a");
  * numerics are not set by the evaluator; the effective flags are recorded;
  * full provenance: base commit + v0.9 patch hash + clear_lewm source digest, process /
    package / GPU identity, sha256 of every imported runtime file, model env vars,
    per-episode start steps, padded history slots and outcomes, solver trace;
  * a read-only audit of the v0.8 Reacher task-termination gate;
  * manifests/v0.9 = v0.8 manifests with the 3 implicit protocol fields of the seed-42
    Moderate manifests written out; the loader requires every protocol field.
Model specifics (runtime code, history length, INVERSE_* switches) come from the caller.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

from . import causal_history_20261021 as causal_history
from . import validator_20261021 as provenance

BENCHMARK_VERSION = "v1.0.0-dev"
BENCHMARK_LABEL = "CLEAR-LeWM v1.0.0 development"
BASE_VERSION = "v0.8.0"
BASE_COMMIT = "e8292bb0eb796f52220c061c2568ec1984a48011"
TREE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = Path(__file__).resolve().parent
PROVENANCE_FILE = TREE_ROOT / "CLEAR_V09_PROVENANCE.json"
LEGACY_SWITCHES = (
    "INTACT_GUARDED_CEM",
    "INTACT_EVAL_ACTION_HISTORY",
    "INTACT_CLEAR_HISTORY",
)


def reject_legacy_switches() -> None:
    for name in LEGACY_SWITCHES:
        if os.environ.get(name) not in (None, "", "0", "none"):
            raise ValueError(
                f"{name} is unsupported: use --solver-spec / --history-blocks"
            )


def tree_provenance() -> dict:
    """Compute the identity of the running evaluator."""
    files = {
        p.name: provenance.sha256_file(p) for p in sorted(PACKAGE_DIR.glob("*.py"))
    }
    declared = {}
    if PROVENANCE_FILE.is_file():
        declared = json.loads(PROVENANCE_FILE.read_text())
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "benchmark_label": BENCHMARK_LABEL,
        "base_version": BASE_VERSION,
        "base_commit": BASE_COMMIT,
        "v09_patch_sha256": declared.get("patch_sha256"),
        "v09_source_digest": declared.get("clear_lewm_digest"),
        "clear_lewm_digest": provenance.digest_of(files),
        "clear_lewm_files": files,
    }


def _typed(value):
    if isinstance(value, str):
        if value in ("true", "false"):
            return value == "true"
        for cast in (int, float):
            try:
                return cast(value)
            except ValueError:
                pass
    return value


def load_solver_spec(path) -> dict | None:
    return json.loads(Path(path).read_text()) if path else None


def apply_solver_spec(cfg, spec: dict | None, inference_mode: str) -> None:
    """Apply a planners_20261021 spec to an open solver configuration."""
    if spec is None:
        return
    kind = spec.get("kind")
    if kind not in ("direct", "search"):
        raise ValueError(f"unknown planner kind {kind!r}")
    if (kind == "direct") != (inference_mode == "direct"):
        raise ValueError(
            f"planner kind {kind} does not match inference mode {inference_mode}"
        )
    if int(spec.get("batch_size", 1)) != 1:
        raise ValueError("solver batch size must be 1 (eval_rule_20261021 section 3)")
    if spec.get("target"):
        cfg.solver._target_ = spec["target"]
    if kind == "search":
        cfg.solver.num_samples = int(spec["num_samples"])
        cfg.solver.n_steps = int(spec["n_steps"])
        cfg.solver.topk = int(spec["topk"])
        cfg.solver.var_scale = float(spec["var_scale"])
    for key, value in spec.get("extra", {}).items():
        cfg.solver[key] = _typed(value)
    cfg.solver.batch_size = 1


def history_spec(
    history_blocks: int, history_block_size: int | None, action_block: int
):
    spec = causal_history.HistorySpec.from_dict(
        {"n_blocks": int(history_blocks or 0), "block_size": history_block_size},
        default_block_size=action_block,
    )
    if spec.uses_history and spec.block_size != int(action_block):
        raise ValueError(
            f"history block size {spec.block_size} != plan action_block {action_block} "
            "(exact block width required)"
        )
    return spec


def wrap_history(
    attached_policy,
    is_model: bool,
    dataset,
    episodes,
    start_steps,
    spec,
    placeholder: str,
):
    """Causal history for history models, no action input for the others (rule (a))."""
    if not is_model:
        if spec.uses_history:
            raise ValueError("an action-history spec needs a model policy")
        records = [
            {"env": i, "episode": int(e), "start_step": int(s), "padded_slots": 0}
            for i, (e, s) in enumerate(zip(episodes, start_steps))
        ]
        return attached_policy, causal_history.protocol_record(spec), lambda: records
    wrapped, record = causal_history.wrap_policy(
        attached_policy, dataset, episodes, start_steps, spec, placeholder
    )
    return wrapped, record, wrapped.episode_records


# Optional diagnostic trace hooks
def load_trace_hooks():
    path = os.environ.get("EVAL20261021_TRACE_HOOKS")
    if not path:
        return None
    spec = importlib.util.spec_from_file_location("trace_hooks_20261021", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reacher termination audit
class ReacherTerminationAudit:
    """Read-only audit of the v0.8 Reacher task-termination gate.

    dm_control's Environment.step/reset are wrapped for bookkeeping only (the original
    methods run unchanged): inner dm-control steps, LAST timesteps, auto-reset steps,
    steps
    whose task lacks CLEAR's gate flag, and terminations the gate suppressed (the task
    class's own get_termination, a pure read).  Restored by close().
    """

    def __init__(self):
        from dm_control.rl import control

        self._control = control
        self._orig = (control.Environment.step, control.Environment.reset)
        self.record = {
            "inner_steps": 0,
            "dmc_last_timesteps": 0,
            "dmc_autoreset_steps": 0,
            "gate_missing_steps": 0,
            "suppressed_task_terminations": 0,
            "episodes_with_suppressed_termination": 0,
            "env_resets": 0,
            "audit_errors": 0,
            "gate_at_evaluate_start": None,
            "gate_at_evaluate_end": None,
        }
        rec, orig_step, orig_reset = self.record, self._orig[0], self._orig[1]

        def reset(env, *a, **k):
            rec["env_resets"] += 1
            env._clear_v09_suppressed = False
            return orig_reset(env, *a, **k)

        def step(env, action):
            try:
                if env._reset_next_step:
                    rec["dmc_autoreset_steps"] += 1
                if not getattr(env._task, "_clear_lewm_termination_disabled", False):
                    rec["gate_missing_steps"] += 1
            except Exception:  # noqa: BLE001
                rec["audit_errors"] += 1
            ts = orig_step(env, action)
            rec["inner_steps"] += 1
            if ts.last():
                rec["dmc_last_timesteps"] += 1
            try:
                if type(env._task).get_termination(env._task, env._physics) is not None:
                    rec["suppressed_task_terminations"] += 1
                    if not getattr(env, "_clear_v09_suppressed", False):
                        env._clear_v09_suppressed = True
                        rec["episodes_with_suppressed_termination"] += 1
            except Exception:  # noqa: BLE001
                rec["audit_errors"] += 1
            return ts

        control.Environment.step = step
        control.Environment.reset = reset

    @staticmethod
    def gate_state(world):
        out = []
        for wrapped in world.envs.envs:
            try:
                out.append(
                    bool(
                        getattr(
                            wrapped.unwrapped.env.task,
                            "_clear_lewm_termination_disabled",
                            False,
                        )
                    )
                )
            except Exception as exc:  # noqa: BLE001
                out.append(f"error: {type(exc).__name__}")
        return out

    def ok(self) -> bool:
        r = self.record
        gates = (r["gate_at_evaluate_start"] or []) + (r["gate_at_evaluate_end"] or [])
        return bool(
            r["inner_steps"] > 0
            and r["dmc_last_timesteps"] == 0
            and r["dmc_autoreset_steps"] == 0
            and r["gate_missing_steps"] == 0
            and gates
            and all(g is True for g in gates)
        )

    def close(self):
        self._control.Environment.step, self._control.Environment.reset = self._orig


def source_roots(runtime_dir, upstream_dir) -> list[str]:
    return [str(PACKAGE_DIR)] + [
        str(p) for p in (runtime_dir, upstream_dir) if p is not None
    ]
