from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_community_leaderboard_is_current():
    result = subprocess.run(
        [sys.executable, "scripts/build_community_leaderboard.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_training_tracks_stay_out_of_the_historical_chart(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.build_community_leaderboard import _comparison_models, _group_tracks

    entries = [
        {"benchmark_version": version, "training_data_track": track}
        for version in ("v0.5", "v0.8")
        for track in ("standard-data", "external-data")
    ]
    historical, extra = _group_tracks(entries)
    assert historical == [entries[0]]
    assert [g["submissions"] for g in extra] == [
        [entries[1]],
        [entries[3]],
        [entries[2]],
    ]
    registry = {
        "matched_official_reference": {"method": "reference"},
        "submissions": historical,
        "additional_tracks": extra,
    }
    assert _comparison_models(registry) == [{"method": "reference"}, entries[0]]


def test_partial_external_result_has_its_own_section(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.build_community_leaderboard import _group_tracks, render_readme

    entry = {
        "benchmark_version": "v0.8",
        "training_data_track": "external-data",
        "method": "Synthetic planner",
        "method_card": "example/METHOD_CARD.md",
        "contact_github": "example",
        "verification": "self-reported",
        "results": [
            {
                "task": "pusht",
                "protocol": "strict",
                "success_rate_percent": 37,
                "random_success_rate_percent": 7,
                "excess_over_random_pp": 30,
            }
        ],
    }
    historical, extra = _group_tracks([entry])
    text = render_readme({"submissions": historical, "additional_tracks": extra})
    before, after = text.split("### Community submissions · v0.8 · external-data")
    assert "Synthetic planner" not in before
    assert "Synthetic planner" in after
    assert "| PushT | - | 37% / 7% (+30 pp) |" in after
