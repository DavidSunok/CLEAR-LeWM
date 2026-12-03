"""Inherited v0.9 protocol checks and current evaluator provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf, open_dict

from clear_lewm import causal_history_20261021 as ch
from clear_lewm import evaluation_runtime
from clear_lewm.cli import build_parser
from clear_lewm.protocols import protocol_from_dict

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("pusht", "cube", "reacher", "tworoom")


def test_v09_manifests_carry_every_protocol_field():
    for path in sorted((ROOT / "manifests" / "v0.9").glob("*/*.json")):
        protocol_from_dict(json.loads(path.read_text())["protocol"], strict=True)


def test_seed42_moderate_fix_changes_nothing_but_the_written_out_defaults():
    v08 = ROOT / "manifests" / "v0.8"
    if not v08.is_dir():
        pytest.skip("v0.8 manifests are not part of this mirror")
    for task in TASKS:
        for path in sorted((v08 / task).glob("*.json")):
            old = json.loads(path.read_text())
            new = json.loads(
                (ROOT / "manifests" / "v0.9" / task / path.name).read_text()
            )
            assert new["pairs"] == old["pairs"] and new["dataset"] == old["dataset"]
            assert protocol_from_dict(new["protocol"]) == protocol_from_dict(
                old["protocol"]
            )
            if path.name != "moderate-seed42-n100.json":
                assert new == old
            else:
                assert set(new["protocol"]) - set(old["protocol"]) == {
                    "reacher_success_mode",
                    "reacher_endpoint_threshold_m",
                    "tworoom_goal_side_required",
                }
                with pytest.raises(ValueError, match="missing field"):
                    protocol_from_dict(old["protocol"], strict=True)


def _cfg():
    return OmegaConf.create(
        {
            "solver": {
                "_target_": "stable_worldmodel.solver.CEMSolver",
                "batch_size": 1,
                "num_samples": 300,
                "var_scale": 1.0,
                "n_steps": 30,
                "topk": 30,
            }
        }
    )


GUARDED_A = {
    "kind": "search",
    "config": "timed_cem",
    "target": "abcd_solvers.GuardedCEMSolver",
    "batch_size": 1,
    "num_samples": 128,
    "n_steps": 3,
    "topk": 16,
    "var_scale": 0.25,
    "actor_warmstart": True,
    "extra": {
        "update_alpha": "1.0",
        "std_floor": "0.0001",
        "std_cap": "10.0",
        "actor_covariance": "false",
        "actor_cov_target_rms": "0.25",
        "actor_cov_min": "0.05",
        "actor_cov_max": "0.5",
        "trust_lambda": "0.0",
    },
}


def test_guarded_a_spec_reproduces_the_v08_guarded_cem_hook():
    cfg = _cfg()
    with open_dict(cfg):
        evaluation_runtime.apply_solver_spec(cfg, GUARDED_A, "cem")
    hook = {
        "_target_": "abcd_solvers.GuardedCEMSolver",
        "num_samples": 128,
        "n_steps": 3,
        "topk": 16,
        "var_scale": 0.25,
        "update_alpha": 1.0,
        "std_floor": 0.0001,
        "std_cap": 10.0,
        "actor_covariance": False,
        "actor_cov_target_rms": 0.25,
        "actor_cov_min": 0.05,
        "actor_cov_max": 0.5,
        "trust_lambda": 0.0,
        "batch_size": 1,
    }
    got = OmegaConf.to_container(cfg.solver)
    for key, value in hook.items():
        assert got[key] == value and type(got[key]) is type(value), key


def test_solver_spec_checks():
    cfg = _cfg()
    with open_dict(cfg):
        with pytest.raises(ValueError):
            evaluation_runtime.apply_solver_spec(
                cfg, dict(GUARDED_A, batch_size=16), "cem"
            )
        with pytest.raises(ValueError):
            evaluation_runtime.apply_solver_spec(cfg, GUARDED_A, "direct")
        direct = {
            "kind": "direct",
            "target": "prior_only_solver.PriorOnlySolver",
            "batch_size": 1,
            "extra": {},
        }
        evaluation_runtime.apply_solver_spec(cfg, direct, "direct")
    assert (
        cfg.solver._target_ == "prior_only_solver.PriorOnlySolver"
        and cfg.solver.num_samples == 300
    )


def test_legacy_switches_are_rejected(monkeypatch):
    evaluation_runtime.reject_legacy_switches()
    monkeypatch.setenv("INTACT_GUARDED_CEM", "1")
    with pytest.raises(ValueError):
        evaluation_runtime.reject_legacy_switches()


def test_history_spec_requires_exact_block_width():
    assert evaluation_runtime.history_spec(0, None, 5).uses_history is False
    assert evaluation_runtime.history_spec(2, None, 5).slots == 10
    with pytest.raises(ValueError):
        evaluation_runtime.history_spec(1, 4, 5)


def test_random_policy_records_without_history():
    policy, record, episodes = evaluation_runtime.wrap_history(
        object(),
        False,
        None,
        [3, 4],
        [0, 9],
        evaluation_runtime.history_spec(0, None, 5),
        "nan",
    )
    assert record["mode"] == "none"
    assert episodes() == [
        {"env": 0, "episode": 3, "start_step": 0, "padded_slots": 0},
        {"env": 1, "episode": 4, "start_step": 9, "padded_slots": 0},
    ]
    with pytest.raises(ValueError):
        evaluation_runtime.wrap_history(
            object(),
            False,
            None,
            [3],
            [0],
            evaluation_runtime.history_spec(1, None, 5),
            "nan",
        )


def test_cli_v09_flags():
    args = build_parser().parse_args(
        [
            "evaluate",
            "--manifest",
            "m.json",
            "--output",
            "o.json",
            "--history-blocks",
            "2",
            "--solver-spec",
            "s.json",
            "--no-history-placeholder",
            "drop",
        ]
    )
    assert (
        args.history_blocks,
        args.history_block_size,
        args.solver_spec,
        args.no_history_placeholder,
    ) == (2, None, "s.json", "drop")
    assert (
        build_parser()
        .parse_args(["evaluate", "--manifest", "m", "--output", "o"])
        .history_blocks
        == 0
    )


def test_tree_provenance_digest_is_recomputed():
    prov = evaluation_runtime.tree_provenance()
    assert prov["benchmark_version"] == "v1.0.0-dev"
    assert prov["base_commit"] == "e8292bb0eb796f52220c061c2568ec1984a48011"
    assert (
        "runner.py" in prov["clear_lewm_files"] and len(prov["clear_lewm_digest"]) == 64
    )
    assert prov["v09_source_digest"] != prov["clear_lewm_digest"]
    runner = ROOT / "clear_lewm" / "runner.py"
    assert (
        prov["clear_lewm_files"]["runner.py"]
        == hashlib.sha256(runner.read_bytes()).hexdigest()
    )


def test_shared_history_module_is_the_package_copy():
    for pkg in (
        ROOT.parent / "causal_history_20261021.py",
        ROOT.parent.parent / "causal_history_20261021.py",
    ):
        if pkg.is_file():
            assert (
                pkg.read_bytes()
                == (ROOT / "clear_lewm" / "causal_history_20261021.py").read_bytes()
            )


def test_no_history_placeholder_hides_the_row_t_action():
    seen = []

    class Inner:
        def get_action(self, info, **kw):
            seen.append(info["action"])
            return np.zeros((1, 2))

    wrapped, record = ch.wrap_policy(Inner(), None, [1], [7], ch.HistorySpec(0, 0))
    wrapped.get_action({"action": np.ones((1, 1, 2))})
    assert (
        record["current_dataset_row_action_used"] is False and np.isnan(seen[0]).all()
    )
