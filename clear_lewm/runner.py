from __future__ import annotations

import hashlib
import json
import os
import random
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MethodType

import numpy as np

from . import evaluation_runtime
from . import validator_20261021 as provenance
from .datasets import file_sha256, hdf5_dataset_path, metadata_fingerprint
from .environment import collect_environment, require_official_stable_worldmodel
from .manifests import load_manifest
from .metrics import (
    load_random_floor,
    load_success_trace,
    random_floor_summary,
    summarize_success,
)
from .protocols import ProtocolSpec, normalize_task, protocol_from_dict
from .references import (
    PRIVILEGED_BRAKING,
    REFERENCE_POLICIES,
    PrivilegedBraking,
    braking_angle_mode,
    random_draw_seeds,
)
from .runtime import audit_hydra_targets, configure_import_paths
from .tasks import (
    cube_symmetry_angle_deg,
    quaternion_angle_deg,
    reacher_joint_error,
)
from .tworoom_runtime import install_topology_success, topology_audit_records

OFFICIAL_DATASETS = {
    "pusht": "pusht_expert_train",
    "reacher": "dmc/reacher_random",
    "tworoom": "tworoom",
    "cube": "ogbench/cube_single_expert",
}

BENCHMARK_VERSION = evaluation_runtime.BENCHMARK_VERSION
BENCHMARK_LABEL = evaluation_runtime.BENCHMARK_LABEL
PLANNERS = ("cem", "adam", "dinowm-gd")
NON_MODEL_POLICIES = ("random", *REFERENCE_POLICIES)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    try:
        import torch

        if torch.is_tensor(value):
            return value.detach().cpu().tolist()
    except ImportError:
        pass
    return value


def _seed_everything(seed: int, cpu_threads: int | None = None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        effective_threads = (
            cpu_threads
            if cpu_threads is not None
            else int(os.environ.get("CLEAR_LEWM_CPU_THREADS", "1"))
        )
        if effective_threads < 1:
            raise ValueError("cpu_threads must be at least 1")
        torch.set_num_threads(effective_threads)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _portable_manifest_path(path: Path) -> str:
    parts = path.parts
    if "manifests" in parts:
        index = parts.index("manifests")
        return Path(*parts[index:]).as_posix()
    return path.name


def _checkpoint_file(policy: str, data_root: Path) -> tuple[Path | None, Path]:
    candidate = data_root / "checkpoints" / policy
    if candidate.is_file():
        return candidate, candidate.parent
    if candidate.is_dir():
        files = sorted(candidate.glob("*.pt"))
        return (files[0] if len(files) == 1 else None), candidate
    return None, candidate


def _checkpoint_record(policy: str, data_root: Path) -> dict | None:
    if policy == "random":
        return None
    weights, directory = _checkpoint_file(policy, data_root)
    record = {"policy_id": policy}
    if weights is not None:
        record["runtime_file"] = weights.name
        record["runtime_sha256"] = file_sha256(weights)
    config = directory / "config.json"
    if config.exists():
        record["config_sha256"] = file_sha256(config)
    source = directory / "source.json"
    if source.exists():
        record["source"] = json.loads(source.read_text())
    return record


def _audit_checkpoint_targets(
    policy: str,
    data_root: Path,
    upstream_dir: Path,
    runtime_dir: Path | None,
) -> dict:
    _, directory = _checkpoint_file(policy, data_root)
    config = directory / "config.json"
    if not config.is_file():
        return {"available": False, "custom_runtime_verified": False, "targets": []}
    audit = audit_hydra_targets(config, upstream_dir, runtime_dir)
    audit["available"] = True
    return audit


def _audit_checkpoint_state(model, policy: str, data_root: Path, strict: bool) -> dict:
    import torch

    checkpoint, _ = _checkpoint_file(policy, data_root)
    if checkpoint is None:
        if strict:
            raise RuntimeError(f"Cannot audit an ambiguous checkpoint: {policy}")
        return {"available": False, "strict_required": strict}
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state, strict=False)
    audit = {
        "available": True,
        "strict_required": strict,
        "checkpoint_tensors": len(state),
        "model_tensors": len(model.state_dict()),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }
    if strict and (audit["missing_keys"] or audit["unexpected_keys"]):
        raise RuntimeError(
            "Strict checkpoint audit failed: "
            f"missing={audit['missing_keys']}, unexpected={audit['unexpected_keys']}"
        )
    return audit


def _load_paired_random_trace(
    path: str | Path,
    *,
    manifest_sha256: str,
    task: str,
    protocol_name: str,
    policy_seed: int,
):
    path = Path(path)
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError("Paired random results must be a CLEAR result JSON object")
    expected = {
        "schema_version": "clear-lewm-result-v1",
        "benchmark_version": BENCHMARK_VERSION,
        "manifest_sha256": manifest_sha256,
        "task": task,
        "policy_seed": policy_seed,
    }
    mismatches = [key for key, value in expected.items() if payload.get(key) != value]
    if payload.get("protocol", {}).get("name") != protocol_name:
        mismatches.append("protocol")
    if payload.get("checkpoint") is not None:
        mismatches.append("checkpoint")
    if payload.get("reference") is not None:
        mismatches.append("reference")
    if mismatches:
        raise ValueError(
            "Paired random result identity mismatch: " + ", ".join(mismatches)
        )
    return load_success_trace(path)


def _evaluate_further_draws(world, make_policy, seeds, evaluate) -> list:
    """Run one more random draw per policy seed on the same pairs.

    Each draw attaches a fresh policy, so its seed alone fixes its actions.
    Returns the episode outcomes of each draw, in the order of ``seeds``.
    """
    outcomes = []
    for draw_seed in seeds:
        world.set_policy(make_policy(draw_seed))
        outcomes.append(np.asarray(evaluate()["episode_successes"], dtype=bool))
    return outcomes


def _load_normalization_episodes(path: str | Path) -> np.ndarray:
    """Read the episode ids whose rows fit the normalization statistics.

    Accepts a JSON list of integers or an object with an ``episodes`` list.
    """
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict):
        payload = payload.get("episodes")
    if not isinstance(payload, list) or not payload:
        raise ValueError(
            "normalization episodes must be a non-empty JSON list of episode ids "
            'or an object {"episodes": [...]}'
        )
    if any(type(episode) is not int for episode in payload):
        raise ValueError("normalization episode ids must be integers")
    return np.asarray(sorted(set(payload)))


def _normalization_row_mask(dataset, episodes: np.ndarray) -> tuple[str, np.ndarray]:
    """Return the episode column name and the row mask selecting ``episodes``."""
    for column in ("episode_idx", "ep_idx"):
        try:
            episode_column = np.asarray(dataset.get_col_data(column)).reshape(-1)
        except KeyError:
            continue
        mask = np.isin(episode_column, episodes)
        if not mask.any():
            raise ValueError(
                "No dataset rows belong to the requested normalization episodes"
            )
        missing = np.setdiff1d(episodes, episode_column[mask])
        if missing.size:
            raise ValueError(
                f"Normalization episode ids absent from dataset: {missing.tolist()}"
            )
        return column, mask
    raise ValueError("Dataset has no episode column (episode_idx or ep_idx)")


def _fit_normalizers(dataset, columns, scaler_factory, row_mask=None) -> dict:
    """Fit one scaler per non-pixel column, optionally on a subset of rows.

    ``row_mask`` restricts the fit to the selected rows; ``None`` reproduces the
    v0.8 behavior of fitting on every finite row of the evaluation dataset.
    Non-action columns share their scaler with the matching ``goal_`` column.
    """
    process = {}
    for column in columns:
        if column == "pixels":
            continue
        values = np.asarray(dataset.get_col_data(column))
        keep = ~np.isnan(values).any(axis=1)
        if row_mask is not None:
            keep &= np.asarray(row_mask, dtype=bool)
        scaler = scaler_factory()
        scaler.fit(values[keep])
        process[column] = scaler
        if column != "action":
            process[f"goal_{column}"] = scaler
    return process


def _install_batched_lewm_criterion(model) -> None:
    """Fix the missing CEM sample axis in canonical LeWM's batched cost."""
    import torch.nn.functional as functional

    def criterion(self, info_dict: dict):
        predicted = info_dict["predicted_emb"]
        goal = info_dict["goal_emb"]
        if goal.ndim == predicted.ndim - 1:
            goal = goal.unsqueeze(1)
        goal = goal[..., -1:, :].expand_as(predicted)
        return functional.mse_loss(
            predicted[..., -1:, :],
            goal[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, predicted.ndim)))

    model.criterion = MethodType(criterion, model)


def _image_transform(image_size: int):
    import torch
    from torchvision.transforms import v2 as transforms

    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            transforms.Resize(size=image_size),
        ]
    )


def _compose_config(task: str, upstream_dir: Path, planner: str = "cem"):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    if planner not in PLANNERS:
        raise ValueError(
            f"Unknown planner: {planner}. Expected one of: {', '.join(PLANNERS)}"
        )
    config_dir = upstream_dir / "config" / "eval"
    overrides = [f"solver={planner}"] if planner == "adam" else []
    with initialize_config_dir(version_base=None, config_dir=str(config_dir.resolve())):
        cfg = compose(config_name=task, overrides=overrides)
    if planner == "adam":
        with open_dict(cfg):
            cfg.solver._target_ = "clear_lewm.adam.DeviceSafeGradientSolver"
    elif planner == "dinowm-gd":
        from .dinowm_gd import solver_config as dinowm_gd_solver_config

        with open_dict(cfg):
            cfg.solver = OmegaConf.create(dinowm_gd_solver_config())
    return cfg


def _install_cube_success(
    world,
    position_threshold_m: float,
    orientation_threshold_deg: float | None,
    sustained_steps: int,
    symmetry_aware: bool = False,
) -> None:
    def patch_environment(env) -> None:
        original_post_step = env.post_step
        original_set_target = env.set_target_pos
        env._clear_lewm_hold_count = 0

        def set_target_pos(self, cube_id, target_pos, target_quat=None):
            result = original_set_target(cube_id, target_pos, target_quat)
            self._clear_lewm_hold_count = 0
            self._success = False
            return result

        def post_step(self):
            original_post_step()
            qpos = np.asarray(self._data.joint("object_joint_0").qpos)
            target_id = self._cube_target_mocap_ids[0]
            target_pos = np.asarray(self._data.mocap_pos[target_id])
            target_quat = np.asarray(self._data.mocap_quat[target_id])
            position_ok = np.linalg.norm(qpos[:3] - target_pos) <= position_threshold_m
            pose_ok = bool(position_ok)
            if orientation_threshold_deg is not None:
                angle_function = (
                    cube_symmetry_angle_deg if symmetry_aware else quaternion_angle_deg
                )
                angle_deg = float(angle_function(qpos[None, 3:7], target_quat[None])[0])
                pose_ok = bool(pose_ok and angle_deg <= orientation_threshold_deg)
            self._clear_lewm_hold_count = (
                self._clear_lewm_hold_count + 1 if pose_ok else 0
            )
            self._success = self._clear_lewm_hold_count >= sustained_steps

        env.set_target_pos = MethodType(set_target_pos, env)
        env.post_step = MethodType(post_step, env)

    for wrapped in world.envs.envs:
        patch_environment(wrapped.unwrapped)


def _install_pusht_success(world, protocol: ProtocolSpec) -> None:
    def patch_environment(env) -> None:
        original_step = env.step
        original_set_goal = env._set_goal_state
        env._clear_lewm_hold_count = 0

        def set_goal_state(self, goal_state):
            result = original_set_goal(goal_state)
            self._clear_lewm_hold_count = 0
            return result

        def step(self, action):
            observation, reward, _, truncated, info = original_step(action)
            state = np.asarray(observation["state"])
            goal = np.asarray(self.goal_state)
            position_slice = slice(2, 4) if protocol.pusht_block_only else slice(0, 4)
            position_error = float(
                np.linalg.norm(goal[position_slice] - state[position_slice])
            )
            angle_error = abs(float(goal[4] - state[4]))
            angle_error = min(angle_error, 2.0 * np.pi - angle_error)
            success = (
                position_error < protocol.pusht_position_threshold
                and np.degrees(angle_error) < protocol.pusht_angle_threshold_deg
            )
            self._clear_lewm_hold_count = (
                self._clear_lewm_hold_count + 1 if success else 0
            )
            terminated = self._clear_lewm_hold_count >= protocol.hold_steps("pusht")
            info["clear_lewm_hold_count"] = self._clear_lewm_hold_count
            return observation, reward, terminated, truncated, info

        env._set_goal_state = MethodType(set_goal_state, env)
        env.step = MethodType(step, env)

    for wrapped in world.envs.envs:
        patch_environment(wrapped.unwrapped)


def _install_tworoom_success(world, protocol: ProtocolSpec) -> None:
    def patch_environment(env) -> None:
        original_step = env.step
        original_set_goal = env._set_goal_state
        env._clear_lewm_hold_count = 0

        def set_goal_state(self, goal_state):
            result = original_set_goal(goal_state)
            self._clear_lewm_hold_count = 0
            return result

        def step(self, action):
            observation, reward, _, truncated, info = original_step(action)
            distance = float(
                np.linalg.norm(
                    np.asarray(self.agent_position) - np.asarray(self.target_position)
                )
            )
            success = distance < protocol.tworoom_distance_threshold
            self._clear_lewm_hold_count = (
                self._clear_lewm_hold_count + 1 if success else 0
            )
            terminated = self._clear_lewm_hold_count >= protocol.hold_steps("tworoom")
            info["clear_lewm_hold_count"] = self._clear_lewm_hold_count
            return observation, reward, terminated, truncated, info

        env._set_goal_state = MethodType(set_goal_state, env)
        env.step = MethodType(step, env)

    for wrapped in world.envs.envs:
        patch_environment(wrapped.unwrapped)


def _disable_reacher_task_termination(env) -> None:
    """Prevent dm-control auto-reset while CLEAR owns Reacher success."""
    task = env.env.task
    if getattr(task, "_clear_lewm_termination_disabled", False):
        return

    def no_termination(self, physics):
        return None

    task.get_termination = MethodType(no_termination, task)
    task._clear_lewm_termination_disabled = True


def _install_reacher_success(world, protocol: ProtocolSpec) -> None:
    def patch_environment(env) -> None:
        original_step = env.step
        original_reset = env.reset
        original_compile_model = env.compile_model
        original_set_target = env.set_target_qpos
        env._clear_lewm_hold_count = 0
        env._clear_lewm_target_finger_pos = None

        def suppress_upstream_termination(self, step):
            return False

        def compile_model(self, *args, **kwargs):
            result = original_compile_model(*args, **kwargs)
            _disable_reacher_task_termination(self)
            return result

        def reset(self, *args, **kwargs):
            result = original_reset(*args, **kwargs)
            _disable_reacher_task_termination(self)
            self._clear_lewm_hold_count = 0
            return result

        def set_target_qpos(self, target_qpos):
            result = original_set_target(target_qpos)
            self._clear_lewm_hold_count = 0
            if protocol.reacher_success_mode == "endpoint":
                physics = self.env.physics
                saved_qpos = np.asarray(physics.data.qpos).copy()
                saved_qvel = np.asarray(physics.data.qvel).copy()
                physics.data.qpos[:] = np.asarray(target_qpos)
                physics.data.qvel[:] = 0.0
                physics.forward()
                self._clear_lewm_target_finger_pos = np.asarray(
                    physics.named.data.geom_xpos["finger", :2]
                ).copy()
                physics.data.qpos[:] = saved_qpos
                physics.data.qvel[:] = saved_qvel
                physics.forward()
            return result

        def step(self, action):
            observation, reward, _, truncated, info = original_step(action)
            if protocol.reacher_success_mode == "endpoint":
                if self._clear_lewm_target_finger_pos is None:
                    raise RuntimeError("Reacher endpoint target was not initialized")
                current = np.asarray(
                    self.env.physics.named.data.geom_xpos["finger", :2]
                )
                endpoint_error = float(
                    np.linalg.norm(current - self._clear_lewm_target_finger_pos)
                )
                success = endpoint_error <= protocol.reacher_endpoint_threshold_m
            else:
                qpos = np.asarray(self.env.physics.data.qpos)
                target = np.asarray(self.env.task.target_qpos)
                errors = reacher_joint_error(
                    qpos, target, protocol.resolved_reacher_angle_mode()
                )
                joint_error = float(np.max(errors))
                success = joint_error < protocol.reacher_joint_threshold_rad
            self._clear_lewm_hold_count = (
                self._clear_lewm_hold_count + 1 if success else 0
            )
            terminated = self._clear_lewm_hold_count >= protocol.hold_steps("reacher")
            info["clear_lewm_hold_count"] = self._clear_lewm_hold_count
            return observation, reward, terminated, truncated, info

        env.compile_model = MethodType(compile_model, env)
        env.reset = MethodType(reset, env)
        _disable_reacher_task_termination(env)
        env._is_terminated = MethodType(suppress_upstream_termination, env)
        env.set_target_qpos = MethodType(set_target_qpos, env)
        env.step = MethodType(step, env)

    for wrapped in world.envs.envs:
        patch_environment(wrapped.unwrapped)


def _install_task_success(world, task: str, protocol: ProtocolSpec) -> None:
    if task == "cube":
        _install_cube_success(
            world,
            position_threshold_m=protocol.cube_position_threshold_m,
            orientation_threshold_deg=protocol.cube_orientation_threshold_deg,
            sustained_steps=protocol.hold_steps("cube"),
            symmetry_aware=protocol.cube_symmetry_aware,
        )
    elif task == "pusht":
        _install_pusht_success(world, protocol)
    elif task == "reacher":
        _install_reacher_success(world, protocol)
    elif protocol.tworoom_collision_mode == "swept":
        install_topology_success(world, protocol)
    else:
        _install_tworoom_success(world, protocol)


def evaluate_manifest(
    manifest_path: str | Path,
    policy: str,
    output: str | Path,
    cache_dir: str | Path | None = None,
    dataset_name: str | None = None,
    dataset_path: str | Path | None = None,
    upstream_dir: str | Path | None = None,
    runtime_dir: str | Path | None = None,
    policy_seed: int | None = None,
    num_samples: int | None = None,
    n_steps: int | None = None,
    topk: int | None = None,
    actor_warmstart: bool | None = None,
    inference_mode: str = "cem",
    direct_target_mode: str = "query",
    random_results: str | Path | None = None,
    video_dir: str | Path | None = None,
    policy_label: str | None = None,
    solver_batch_size: int | None = None,
    cpu_threads: int | None = None,
    matmul_precision: str | None = None,
    strict_checkpoint: bool = False,
    allow_modified_stable_worldmodel: bool = False,
    history_blocks: int = 0,
    history_block_size: int | None = None,
    no_history_placeholder: str = "nan",
    solver_spec: dict | None = None,
    planner: str = "cem",
    normalization_episodes: str | Path | None = None,
    random_draws: int = 1,
) -> dict:
    run_started = time.perf_counter()
    evaluation_runtime.reject_legacy_switches()
    if inference_mode not in {"cem", "direct"}:
        raise ValueError(f"Unknown inference mode: {inference_mode}")
    if solver_spec is not None and planner != "cem":
        raise ValueError("Use either --solver-spec or an alternate --planner")
    if planner not in PLANNERS:
        raise ValueError(
            f"Unknown planner: {planner}. Expected one of: {', '.join(PLANNERS)}"
        )
    if inference_mode == "direct" and planner != "cem":
        raise ValueError("--planner only applies to world-model planning")
    if planner != "cem" and topk is not None:
        raise ValueError("--topk is only supported by the CEM planner")
    if policy in NON_MODEL_POLICIES and planner != "cem":
        raise ValueError("--planner requires a world-model policy")
    if random_draws < 1:
        raise ValueError("random_draws must be at least 1")
    if random_draws > 1 and policy != "random":
        raise ValueError("--random-draws requires --policy random")
    if planner == "dinowm-gd" and actor_warmstart is True:
        raise ValueError(
            "--planner dinowm-gd does not support actor-prior initialization; "
            "use --actor-warmstart off"
        )
    if direct_target_mode not in {"query", "goal", "query_horizon"}:
        raise ValueError(f"Unknown direct target mode: {direct_target_mode}")
    if inference_mode == "direct" and actor_warmstart is False:
        raise ValueError("Direct inference requires the checkpoint action head")
    os.environ.setdefault("MUJOCO_GL", "egl")
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    task = normalize_task(manifest["task"])
    protocol = protocol_from_dict(manifest["protocol"], strict=True)
    if policy == PRIVILEGED_BRAKING and task != "reacher":
        raise ValueError(
            f"{PRIVILEGED_BRAKING} is a Reacher reference, not one for {task}"
        )
    upstream_dir = Path(
        upstream_dir or Path(__file__).resolve().parents[1] / "third_party" / "le-wm"
    ).resolve()
    runtime_dir = Path(runtime_dir).resolve() if runtime_dir is not None else None
    direct_solver = None
    if inference_mode == "direct":
        if runtime_dir is None:
            raise ValueError("Direct inference requires --runtime-dir")
        direct_solver_path = runtime_dir / "prior_only_solver.py"
        if not direct_solver_path.is_file():
            raise FileNotFoundError(f"Direct solver is missing: {direct_solver_path}")
        direct_solver = {
            "file": direct_solver_path.name,
            "sha256": file_sha256(direct_solver_path),
        }
        os.environ["INVERSE_DIRECT_TARGET_MODE"] = direct_target_mode
    import_paths = configure_import_paths(upstream_dir, runtime_dir)

    try:
        import hydra
        import stable_worldmodel as swm
        import torch
        from omegaconf import OmegaConf, open_dict
        from sklearn import preprocessing
    except ImportError as exc:
        raise RuntimeError(
            "LeWM evaluation dependencies are missing. Install with "
            "`pip install -e '.[lewm]'`."
        ) from exc

    if not allow_modified_stable_worldmodel:
        require_official_stable_worldmodel()

    seed = int(policy_seed if policy_seed is not None else manifest["policy_seed"])
    draw_seeds = random_draw_seeds(seed, random_draws)
    random_trace = (
        _load_paired_random_trace(
            random_results,
            manifest_sha256=manifest_sha256,
            task=task,
            protocol_name=protocol.name,
            policy_seed=seed,
        )
        if random_results
        else None
    )
    paired_floor = load_random_floor(random_results) if random_results else None
    _seed_everything(seed, cpu_threads=cpu_threads)
    if matmul_precision is not None:
        torch.set_float32_matmul_precision(matmul_precision)
    cfg = _compose_config(task, upstream_dir, planner=planner)
    with open_dict(cfg):
        cfg.eval.num_eval = len(manifest["pairs"])
        cfg.eval.goal_offset_steps = int(protocol.goal_offset)
        cfg.eval.eval_budget = int(protocol.eval_budget)
        cfg.world.num_envs = len(manifest["pairs"])
        cfg.world.max_episode_steps = 2 * int(protocol.eval_budget)
        cfg.seed = seed
        cfg.policy = policy
        if cache_dir is not None:
            cfg.cache_dir = str(Path(cache_dir).resolve())
        if dataset_name is not None:
            cfg.eval.dataset_name = dataset_name
        if num_samples is not None:
            cfg.solver.num_samples = int(num_samples)
        if n_steps is not None:
            cfg.solver.n_steps = int(n_steps)
        if topk is not None:
            cfg.solver.topk = int(topk)
        if inference_mode == "direct":
            cfg.solver._target_ = "prior_only_solver.PriorOnlySolver"
        if solver_batch_size is not None:
            if solver_batch_size < 1:
                raise ValueError("solver_batch_size must be at least 1")
            cfg.solver.batch_size = int(solver_batch_size)
        if policy not in NON_MODEL_POLICIES:
            evaluation_runtime.apply_solver_spec(cfg, solver_spec, inference_mode)
    history = evaluation_runtime.history_spec(
        history_blocks, history_block_size, int(cfg.plan_config.action_block)
    )
    trace_hooks = evaluation_runtime.load_trace_hooks()

    transform = {
        "pixels": _image_transform(cfg.eval.img_size),
        "goal": _image_transform(cfg.eval.img_size),
    }
    data_root = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    resolved_dataset_name = dataset_name or OFFICIAL_DATASETS[task]
    dataset_kwargs = {
        "keys_to_cache": cfg.dataset.keys_to_cache,
        "cache_dir": data_root,
    }
    source_path = (
        Path(dataset_path)
        if dataset_path is not None
        else hdf5_dataset_path(data_root, resolved_dataset_name)
    )
    dataset = swm.data.HDF5Dataset(path=source_path, **dataset_kwargs)

    expected_fingerprint = manifest["dataset"]["fingerprint"]
    dataset_file = Path(dataset.h5_path)
    if expected_fingerprint["kind"] == "file-sha256":
        actual_fingerprint = file_sha256(dataset_file)
    else:
        actual_fingerprint = metadata_fingerprint(dataset_file)
    if actual_fingerprint != expected_fingerprint["value"]:
        raise ValueError(
            "Evaluation dataset does not match the manifest fingerprint: "
            f"{actual_fingerprint} != {expected_fingerprint['value']}"
        )

    normalization_record = {"scope": "all"}
    normalization_mask = None
    if normalization_episodes is not None:
        normalization_path = Path(normalization_episodes)
        episodes = _load_normalization_episodes(normalization_path)
        episode_column, normalization_mask = _normalization_row_mask(dataset, episodes)
        normalization_record = {
            "scope": "episodes",
            "source": normalization_path.name,
            "sha256": file_sha256(normalization_path),
            "episode_column": episode_column,
            "num_episodes": int(len(episodes)),
            "num_rows": int(normalization_mask.sum()),
        }
    process = _fit_normalizers(
        dataset,
        cfg.dataset.keys_to_cache,
        preprocessing.StandardScaler,
        normalization_mask,
    )

    requested_actor_warmstart = actor_warmstart
    actor_warmstart_effective = None
    cost_counter = None
    solver = None
    reference = None
    if policy == "random":
        attached_policy = swm.policy.RandomPolicy(seed=seed)
        checkpoint = None
        batched_criterion_patch = False
    elif policy == PRIVILEGED_BRAKING:
        attached_policy = PrivilegedBraking(braking_angle_mode(protocol))
        reference = attached_policy.record()
        checkpoint = None
        batched_criterion_patch = False
    else:
        target_audit = _audit_checkpoint_targets(
            policy, data_root, upstream_dir, runtime_dir
        )
        try:
            model = swm.wm.utils.load_pretrained(policy, cache_dir=data_root)
        except TypeError:
            model = swm.wm.utils.load_pretrained(policy)
        model = model.to("cuda").eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        if inference_mode == "direct" and actor_warmstart is None:
            requested_actor_warmstart = True
        elif planner == "dinowm-gd" and actor_warmstart is None:
            requested_actor_warmstart = False
        else:
            requested_actor_warmstart = actor_warmstart
        if requested_actor_warmstart is not None:
            if hasattr(model, "set_actor_warmstart"):
                model.set_actor_warmstart(requested_actor_warmstart)
            elif hasattr(model, "actor_warmstart"):
                model.actor_warmstart = bool(requested_actor_warmstart)
        actor_warmstart_effective = getattr(model, "actor_warmstart", None)
        if actor_warmstart_effective is not None:
            actor_warmstart_effective = bool(actor_warmstart_effective)
        if planner == "dinowm-gd":
            # This solver initializes its own action tensor and never invokes
            # the model's action head, even when the model exposes one.
            actor_warmstart_effective = False
        batched_criterion_patch = False
        canonical_lewm = (
            type(model).__module__ == "stable_worldmodel.wm.lewm.lewm"
            and type(model).__name__ == "LeWM"
        )
        legacy_lewm = (
            type(model).__module__ == "jepa" and type(model).__name__ == "JEPA"
        )
        if planner == "dinowm-gd":
            from .dinowm_gd import install_terminal_latent_mean_criterion

            install_terminal_latent_mean_criterion(model)
        elif int(cfg.solver.batch_size) > 1 and (canonical_lewm or legacy_lewm):
            _install_batched_lewm_criterion(model)
            batched_criterion_patch = True
        checkpoint = _checkpoint_record(policy, data_root)
        checkpoint["target_audit"] = target_audit
        checkpoint["state_dict_audit"] = _audit_checkpoint_state(
            model, policy, data_root, strict=strict_checkpoint
        )
        cost_counter = provenance.CostCallCounter(model)
        if trace_hooks is not None and not trace_hooks.install_model(model):
            raise RuntimeError(
                "trace hooks requested but could not be installed on the model"
            )
        plan_config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        attached_policy = swm.policy.WorldModelPolicy(
            solver=solver,
            config=plan_config,
            process=process,
            transform=transform,
        )

    episodes = [pair["episode_id"] for pair in manifest["pairs"]]
    start_steps = [pair["start_step"] for pair in manifest["pairs"]]
    attached_policy, history_record, episode_records = evaluation_runtime.wrap_history(
        attached_policy,
        policy not in NON_MODEL_POLICIES,
        dataset,
        episodes,
        start_steps,
        history,
        no_history_placeholder,
    )
    if trace_hooks is not None and history.uses_history:
        trace_hooks.install_history(type(attached_policy))
    reacher_audit = (
        evaluation_runtime.ReacherTerminationAudit()
        if task == "reacher" and protocol.success_mode == "task-sustained"
        else None
    )
    world = swm.World(**cfg.world, image_shape=(224, 224))
    try:
        if protocol.success_mode == "task-sustained":
            _install_task_success(world, task, protocol)
        elif task == "cube" and protocol.success_mode == "cube-pose":
            assert protocol.cube_orientation_threshold_deg is not None
            _install_cube_success(
                world,
                position_threshold_m=protocol.cube_position_threshold_m,
                orientation_threshold_deg=protocol.cube_orientation_threshold_deg,
                sustained_steps=protocol.hold_steps("cube"),
                symmetry_aware=protocol.cube_symmetry_aware,
            )
        world.set_policy(attached_policy)
        if reacher_audit is not None:
            reacher_audit.record["gate_at_evaluate_start"] = reacher_audit.gate_state(
                world
            )
        numerics_start = provenance.numerics_snapshot()
        evaluation_started = time.perf_counter()
        evaluate_kwargs = {
            "dataset": dataset,
            "start_steps": start_steps,
            "goal_offset": protocol.goal_offset,
            "eval_budget": protocol.eval_budget,
            "episodes_idx": episodes,
            "callables": OmegaConf.to_container(
                cfg.eval.get("callables"), resolve=True
            ),
        }
        raw_metrics = world.evaluate(
            **evaluate_kwargs, video=Path(video_dir) if video_dir else None
        )
        evaluation_seconds = time.perf_counter() - evaluation_started
        numerics_end = provenance.numerics_snapshot()
        topology_records = (
            topology_audit_records()
            if task == "tworoom" and protocol.tworoom_collision_mode == "swept"
            else []
        )
        if reacher_audit is not None:
            reacher_audit.record["gate_at_evaluate_end"] = reacher_audit.gate_state(
                world
            )
            reacher_audit.close()  # The audit describes the paired draw alone.
        floor_started = time.perf_counter()
        further_draws = _evaluate_further_draws(
            world,
            lambda draw_seed: swm.policy.RandomPolicy(seed=draw_seed),
            draw_seeds[1:],
            lambda: world.evaluate(**evaluate_kwargs, video=None),
        )
        floor_seconds = time.perf_counter() - floor_started
    finally:
        if reacher_audit is not None:
            reacher_audit.close()
        world.close()

    episode_successes = np.asarray(raw_metrics["episode_successes"], dtype=bool)
    random_floor = None
    if further_draws:
        draws = np.stack([episode_successes, *further_draws])
        random_floor = {
            "policy_seeds": draw_seeds,
            "episode_successes": draws.tolist(),
            **random_floor_summary(draws),
            "further_draws_seconds": floor_seconds,
        }
    summary = summarize_success(
        episode_successes,
        random_trace=random_trace,
        hold_steps=1,
        seed=seed,
        random_floor=paired_floor,
    )
    summary.pop("final_state_success_rate_percent", None)
    summary.pop("sustained_success_rate_percent", None)
    summary.pop("sustained_steps", None)
    episodes_record = episode_records()
    for record, success in zip(episodes_record, episode_successes.tolist()):
        record["success"] = bool(success)
        record["pair_index"] = record["env"]
    solver_resolved = OmegaConf.to_container(cfg.solver, resolve=True)
    solver_resolved.pop("model", None)
    solver_record = {
        "batch_size": OmegaConf.select(cfg, "solver.batch_size"),
        "num_samples": OmegaConf.select(cfg, "solver.num_samples"),
        "n_steps": OmegaConf.select(cfg, "solver.n_steps"),
        "topk": OmegaConf.select(cfg, "solver.topk"),
    }
    if planner == "adam":
        from .adam import solver_provenance

        solver_record.update(solver_provenance())
    elif planner == "dinowm-gd":
        from .dinowm_gd import DINO_WM_SOURCE

        solver_record.update(
            {
                "action_noise": OmegaConf.select(cfg, "solver.action_noise"),
                "learning_rate": OmegaConf.select(cfg, "solver.lr"),
                "objective": "terminal_visual_latent_mse_mean",
                "source": DINO_WM_SOURCE,
                "update": "manual-sgd",
                "initialization": "random-normal",
                "actor_prior_initialization": False,
                "model_scope": "LeWM visual latents",
                "diagnostics": solver.diagnostics(),
            }
        )
    result = {
        "schema_version": "clear-lewm-result-v1",
        "benchmark_version": BENCHMARK_VERSION,
        "benchmark_label": BENCHMARK_LABEL,
        "evaluator_provenance": evaluation_runtime.tree_provenance(),
        "task": task,
        "protocol": protocol.to_dict(),
        "policy": policy_label or policy,
        "checkpoint": checkpoint,
        "reference": reference,
        "policy_seed": seed,
        "dataset_name": resolved_dataset_name,
        "dataset_file": source_path.name,
        "dataset_fingerprint": expected_fingerprint,
        "normalization": normalization_record,
        "manifest": _portable_manifest_path(manifest_path),
        "manifest_sha256": manifest_sha256,
        "criterion": {
            "cube_position_threshold_m": protocol.cube_position_threshold_m,
            "cube_orientation_threshold_deg": protocol.cube_orientation_threshold_deg,
            "cube_symmetry_aware": protocol.cube_symmetry_aware,
            "pusht_position_threshold": protocol.pusht_position_threshold,
            "pusht_angle_threshold_deg": protocol.pusht_angle_threshold_deg,
            "pusht_block_only": protocol.pusht_block_only,
            "reacher_joint_threshold_rad": protocol.reacher_joint_threshold_rad,
            "reacher_wrap_angles": protocol.reacher_wrap_angles,
            "reacher_angle_mode": protocol.resolved_reacher_angle_mode(),
            "reacher_success_mode": protocol.reacher_success_mode,
            "reacher_endpoint_threshold_m": protocol.reacher_endpoint_threshold_m,
            "tworoom_distance_threshold": protocol.tworoom_distance_threshold,
            "tworoom_crossroom_only": protocol.tworoom_crossroom_only,
            "tworoom_source_window_clean": protocol.tworoom_source_window_clean,
            "tworoom_route_required": protocol.tworoom_route_required,
            "tworoom_goal_side_required": protocol.tworoom_goal_side_required,
            "tworoom_collision_mode": protocol.tworoom_collision_mode,
            "sustained_steps": protocol.hold_steps(task),
        },
        "solver": solver_record,
        "inference": {
            "mode": (
                "direct"
                if inference_mode == "direct"
                else f"pure-{planner}"
                if actor_warmstart_effective is False
                else f"prior-initialized-{planner}"
                if actor_warmstart_effective is True
                else planner
            ),
            "actor_warmstart_requested": requested_actor_warmstart,
            "actor_warmstart_effective": actor_warmstart_effective,
            "direct_target_mode": (
                direct_target_mode if inference_mode == "direct" else None
            ),
            "solver_target": OmegaConf.select(cfg, "solver._target_"),
            "direct_solver": direct_solver,
            "planner": solver_spec,
        },
        "solver_resolved": (
            solver_resolved if policy not in NON_MODEL_POLICIES else None
        ),
        "solver_trace": cost_counter.record() if cost_counter is not None else None,
        "solver_timing": (
            solver.timing_summary() if hasattr(solver, "timing_summary") else None
        ),
        "action_history": history_record,
        "history_spec": history.to_dict(),
        "episodes": episodes_record,
        "numerics_start": numerics_start,
        "numerics_end": numerics_end,
        "process": provenance.process_snapshot(),
        "imported_sources": provenance.imported_sources(
            evaluation_runtime.source_roots(runtime_dir, upstream_dir)
        ),
        "trace_hooks": trace_hooks is not None,
        "metrics": summary,
        "episode_successes": episode_successes.tolist(),
        "random_floor": random_floor,
        "raw_world_metrics": _json_safe(raw_metrics),
        "topology": (
            {
                "episodes": topology_records,
                "route_valid_episodes": sum(
                    record["route_valid"] for record in topology_records
                ),
                "invalid_routes": sum(
                    not record["route_valid"] for record in topology_records
                ),
                "valid_room_crossings": sum(
                    record["valid_room_crossings"] for record in topology_records
                ),
                "collision_contacts": sum(
                    record["collision_contacts"] for record in topology_records
                ),
            }
            if topology_records
            else None
        ),
        "environment": collect_environment(torch, task=task),
        "versions": {
            "torch": torch.__version__,
            "stable_worldmodel": _package_version("stable-worldmodel"),
        },
        "runtime": {
            "batched_lewm_criterion_patch": batched_criterion_patch,
            "cpu_threads": torch.get_num_threads(),
            "custom_runtime": import_paths["custom_runtime"],
            "evaluation_seconds": evaluation_seconds,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "modified_stable_worldmodel_allowed": (allow_modified_stable_worldmodel),
            "reacher_task_termination_gate": (
                task == "reacher" and protocol.success_mode == "task-sustained"
            ),
            "reacher_termination_audit": (
                dict(reacher_audit.record, ok=reacher_audit.ok())
                if reacher_audit is not None
                else None
            ),
            "total_before_serialization_seconds": time.perf_counter() - run_started,
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w") as handle:
            json.dump(_json_safe(result), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return result
