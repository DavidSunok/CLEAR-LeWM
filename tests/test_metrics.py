from __future__ import annotations

import json

import numpy as np
import pytest

from clear_lewm.cli import main
from clear_lewm.metrics import (
    load_random_floor,
    summarize_success,
    sustained_outcomes,
)
from clear_lewm.tasks import quaternion_angle_deg


def test_sustained_success_requires_consecutive_steps():
    trace = np.array(
        [
            [0, 1, 1, 1, 0],
            [1, 1, 0, 1, 1],
            [0, 0, 0, 0, 0],
        ],
        dtype=bool,
    )
    assert sustained_outcomes(trace, 3).tolist() == [True, False, False]


def test_random_adjusted_metrics_are_paired():
    method = [True, True, False, True]
    random = [True, False, False, False]
    report = summarize_success(
        method,
        random_trace=random,
        bootstrap_samples=200,
        seed=3,
    )
    assert report["success_rate_percent"] == 75.0
    assert report["random_success_rate_percent"] == 25.0
    assert report["excess_over_random_pp"] == 50.0
    assert np.isclose(report["normalized_success_percent"], 200.0 / 3.0)


def test_random_floor_is_the_mean_over_draws():
    method = [True, True, False, True]
    draws = [
        [True, False, False, False],
        [True, True, False, False],
        [True, True, True, False],
    ]
    report = summarize_success(
        method,
        random_trace=draws[0],
        bootstrap_samples=200,
        seed=3,
        random_floor=draws,
    )
    assert report["random_success_rate_percent"] == 25.0
    assert report["excess_over_random_pp"] == 50.0
    assert report["random_floor_draws"] == 3
    assert report["random_floor_success_rate_percent"] == 50.0
    assert report["random_floor_sd_pp"] == 25.0
    assert report["excess_over_random_floor_pp"] == 25.0
    with pytest.raises(ValueError, match="same manifest"):
        summarize_success(method, bootstrap_samples=200, random_floor=[[True, False]])


def test_summary_without_a_floor_keeps_its_keys():
    report = summarize_success([True, False], random_trace=[False, False])
    assert not any(key.startswith("random_floor") for key in report)
    assert "excess_over_random_floor_pp" not in report


def test_random_floor_is_read_from_a_random_result(tmp_path):
    result = {"episode_successes": [False, True]}
    path = tmp_path / "random.json"
    path.write_text(json.dumps(result))
    assert load_random_floor(path) is None
    result["random_floor"] = {"episode_successes": [[False, True], [True, True]]}
    path.write_text(json.dumps(result))
    assert load_random_floor(path).tolist() == [[False, True], [True, True]]
    result["random_floor"]["episode_successes"].reverse()
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="paired random run"):
        load_random_floor(path)


def test_summarize_cli_reports_the_random_floor(tmp_path):
    method, random, output = (tmp_path / name for name in ("m", "r", "out"))
    method.write_text(json.dumps({"episode_successes": [True, True, False, True]}))
    floor = [[True, False, False, False], [True, True, True, False]]
    random.write_text(
        json.dumps(
            {
                "episode_successes": floor[0],
                "random_floor": {"episode_successes": floor},
            }
        )
    )
    arguments = ["summarize", str(method), "--random-results", str(random)]
    assert (
        main([*arguments, "--bootstrap-samples", "200", "--output", str(output)]) == 0
    )
    report = json.loads(output.read_text())
    assert report["random_success_rate_percent"] == 25.0
    assert report["random_floor_success_rate_percent"] == 50.0
    assert report["excess_over_random_floor_pp"] == 25.0


def test_quaternion_distance_handles_sign_equivalence():
    identity = np.array([[1.0, 0.0, 0.0, 0.0]])
    negative = -identity
    quarter_turn = np.array([[np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]])
    assert np.isclose(quaternion_angle_deg(identity, negative)[0], 0.0)
    assert np.isclose(quaternion_angle_deg(identity, quarter_turn)[0], 90.0)
