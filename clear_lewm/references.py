"""Reference policies and the seeds of the random floor.

A reference is not a method and cannot be submitted. ``privileged-braking``
reads the simulator's joint state, which the evaluator otherwise reads only to
score, so it shows what the true state gives away without planning or a model.
"""

from __future__ import annotations

import numpy as np

PRIVILEGED_BRAKING = "privileged-braking"
REFERENCE_POLICIES = (PRIVILEGED_BRAKING,)
ANGLE_MODES = ("raw", "all-periodic", "shoulder-periodic")
BRAKING_GAIN = 10.0  # Full torque while a joint is more than 0.1 rad from its goal.
BRAKING_DAMPING = 0.1  # Torque per rad/s of joint speed: brakes near the goal.


def signed_joint_error(current, target, mode: str) -> np.ndarray:
    """Return target minus current joint angles under a DMC Reacher topology."""
    if mode not in ANGLE_MODES:
        raise ValueError(f"Unknown Reacher angle mode: {mode}")
    delta = np.asarray(target, dtype=np.float64) - np.asarray(current, dtype=np.float64)
    if mode == "raw":
        return delta
    wrapped = np.arctan2(np.sin(delta), np.cos(delta))
    if mode == "all-periodic":
        return wrapped
    result = delta.copy()
    result[..., 0] = wrapped[..., 0]
    return result


def braking_angle_mode(protocol) -> str:
    """Return the topology that the braking reference steers by.

    Joint success uses the protocol's own topology. Endpoint success is periodic
    in the unbounded shoulder, like the fingertip, so the shoulder takes the
    short way round.
    """
    if protocol.reacher_success_mode == "endpoint":
        return "shoulder-periodic"
    return protocol.resolved_reacher_angle_mode()


def braking_torque(
    qpos,
    qvel,
    target_qpos,
    mode: str,
    gain: float = BRAKING_GAIN,
    damping: float = BRAKING_DAMPING,
) -> np.ndarray:
    """Turn each joint toward its target angle and brake in proportion to its speed."""
    error = signed_joint_error(qpos, target_qpos, mode)
    speed = np.asarray(qvel, dtype=np.float64)
    return np.clip(gain * error - damping * speed, -1.0, 1.0)


class PrivilegedBraking:
    """Privileged upper reference for Reacher: state feedback, no planning.

    At every action it reads each environment's joint angles, joint speeds and
    target joint angles from the simulator and returns ``braking_torque``.
    """

    seed = None  # stable-worldmodel seeds only the policies that carry a seed.

    def __init__(self, angle_mode: str):
        if angle_mode not in ANGLE_MODES:
            raise ValueError(f"Unknown Reacher angle mode: {angle_mode}")
        self.angle_mode = angle_mode
        self.env = None

    def set_env(self, env) -> None:
        self.env = env

    def get_action(self, info_dict, **kwargs) -> np.ndarray:
        actions = []
        for wrapped in self.env.envs:
            dm_env = wrapped.unwrapped.env
            data = dm_env.physics.data
            target = dm_env.task.target_qpos
            actions.append(
                braking_torque(data.qpos, data.qvel, target, self.angle_mode)
            )
        return np.stack(actions).astype(np.float32)

    def record(self) -> dict:
        return {
            "name": PRIVILEGED_BRAKING,
            "kind": "privileged-state",
            "inputs": ["qpos", "qvel", "target_qpos"],
            "action": "clip(gain * joint_error - damping * qvel, -1, 1)",
            "gain": BRAKING_GAIN,
            "damping": BRAKING_DAMPING,
            "angle_mode": self.angle_mode,
        }


def random_draw_seeds(seed: int, draws: int) -> list[int]:
    """Return the policy seeds of ``draws`` random draws on one manifest.

    The first is the manifest's own seed, so the first draw is the paired random
    run. The others are independent seeds spawned from it.
    """
    if draws < 1:
        raise ValueError("draws must be at least 1")
    children = np.random.SeedSequence(seed).spawn(draws - 1)
    return [int(seed)] + [int(child.generate_state(1)[0]) for child in children]
