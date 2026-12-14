from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from clear_lewm.protocols import get_protocol
from clear_lewm.references import (
    PrivilegedBraking,
    braking_angle_mode,
    braking_torque,
    random_draw_seeds,
    signed_joint_error,
)


def _reacher(qpos, qvel, target_qpos):
    data = SimpleNamespace(qpos=np.array(qpos, float), qvel=np.array(qvel, float))
    task = SimpleNamespace(target_qpos=np.array(target_qpos, float))
    dm_env = SimpleNamespace(physics=SimpleNamespace(data=data), task=task)
    return SimpleNamespace(unwrapped=SimpleNamespace(env=dm_env))


def test_braking_uses_full_torque_far_from_the_goal_and_brakes_near_it():
    far = braking_torque([0.0, 0.0], [0.0, 0.0], [1.0, -1.0], "raw")
    near = braking_torque([0.0, 0.0], [0.0, 0.0], [0.05, 0.0], "raw")
    moving = braking_torque([0.0, 0.0], [2.0, -2.0], [0.0, 0.0], "raw")
    assert far.tolist() == [1.0, -1.0]
    assert np.allclose(near, [0.5, 0.0])
    assert np.allclose(moving, [-0.2, 0.2])


def test_braking_takes_the_short_way_round_the_shoulder_only():
    current, target = [-np.pi + 0.01, -2.7], [np.pi - 0.01, 2.7]
    shoulder = signed_joint_error(current, target, "shoulder-periodic")
    assert np.allclose(shoulder, [-0.02, 5.4])
    assert np.allclose(
        signed_joint_error(current, target, "raw"), [2 * np.pi - 0.02, 5.4]
    )
    both = signed_joint_error(current, target, "all-periodic")
    assert np.allclose(both, [-0.02, 5.4 - 2 * np.pi])
    torque = braking_torque(current, [0.0, 0.0], target, "shoulder-periodic")
    assert np.allclose(torque, [-0.2, 1.0])
    with pytest.raises(ValueError, match="angle mode"):
        signed_joint_error(current, target, "wrapped")


def test_braking_steers_by_the_topology_that_success_measures():
    moderate, strict = get_protocol("moderate"), get_protocol("strict")
    assert braking_angle_mode(moderate) == "shoulder-periodic"
    assert strict.resolved_reacher_angle_mode() == "raw"
    assert braking_angle_mode(strict) == "shoulder-periodic"  # The fingertip wraps.
    assert braking_angle_mode(replace(moderate, reacher_angle_mode="raw")) == "raw"


def test_privileged_braking_reads_every_environment_and_labels_itself():
    policy = PrivilegedBraking("shoulder-periodic")
    envs = [_reacher([0, 0], [0, 0], [1, -1]), _reacher([0, 0], [2, 0], [0, 0])]
    policy.set_env(SimpleNamespace(envs=envs))
    actions = policy.get_action({"pixels": None})
    assert actions.dtype == np.float32
    assert np.allclose(actions, [[1.0, -1.0], [-0.2, 0.0]])
    assert policy.seed is None
    record = policy.record()
    assert record["name"] == "privileged-braking"
    assert record["kind"] == "privileged-state"
    assert record["angle_mode"] == "shoulder-periodic"
    assert (record["gain"], record["damping"]) == (10.0, 0.1)
    with pytest.raises(ValueError, match="angle mode"):
        PrivilegedBraking("wrapped")


def test_random_draw_seeds_start_with_the_paired_seed():
    seeds = random_draw_seeds(42, 4)
    assert seeds == [42, 2684470948, 4091952314, 233227757]
    assert random_draw_seeds(42, 2) == seeds[:2]
    assert random_draw_seeds(0, 3) == [0, 3757552657, 673228719]
    assert random_draw_seeds(7, 1) == [7]
    with pytest.raises(ValueError, match="at least 1"):
        random_draw_seeds(7, 0)
