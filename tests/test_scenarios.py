"""四个 fixtures 场景的端到端特征断言（契约 §12）。"""

from __future__ import annotations

import pytest

from app.risk.rules_engine import get_rules_engine
from app.vision.extractor import replay_scenario, summarize_frames

SCENARIOS = ("normal", "blink", "yawn", "head_down")


@pytest.fixture(scope="module")
def replays():
    return {scenario: replay_scenario(scenario, limit=300) for scenario in SCENARIOS}


def test_all_four_scenarios_have_300_frames(replays):
    for scenario in SCENARIOS:
        payload = replays[scenario]
        assert len(payload["frames"]) == 300, scenario
        assert payload["summary"]["durationMs"] == 19933, scenario


def test_normal_scenario_is_calm(replays):
    summary = replays["normal"]["summary"]
    assert summary["maxPerclos30s"] < 0.10
    assert summary["maxClosedDurationMs"] < 300
    assert summary["maxYawnCount60s"] == 0
    assert summary["maxPitch"] < 5
    frames = replays["normal"]["frames"]
    assert all(frame["distraction"] is False for frame in frames)


def test_blink_scenario_has_800ms_closures(replays):
    summary = replays["blink"]["summary"]
    assert summary["maxPerclos30s"] > 0.15
    assert summary["maxClosedDurationMs"] >= 800
    assert summary["maxYawnCount60s"] == 0


def test_yawn_scenario_counts_three_yawns(replays):
    summary = replays["yawn"]["summary"]
    assert summary["maxYawnCount60s"] >= 3
    assert summary["maxMar"] > 0.6
    assert summary["maxPerclos30s"] < 0.1


def test_head_down_scenario_pitch_but_not_fatigue_high(replays):
    frames = replays["head_down"]["frames"]
    assert max(frame["headPose"]["pitch"] for frame in frames) > 25
    assert any(frame["distraction"] for frame in frames)
    assert replays["head_down"]["summary"]["maxPerclos30s"] < 0.05
    peak = max(frames, key=lambda frame: frame["headPose"]["pitch"])
    features = {k: peak[k] for k in ("ear", "earLeft", "earRight", "mar", "perclos30s", "perclos60s")}
    features.update(
        {
            "closedDurationMs": peak["closedDurationMs"],
            "yawnCount60s": peak["yawnCount60s"],
            "headPose": peak["headPose"],
            "gazeOffset": peak["gazeOffset"],
        }
    )
    decision = get_rules_engine().evaluate(
        features,
        {"speedKph": 110, "continuousDriveMin": 120, "localTime": "12:30", "roadType": "highway"},
    )
    assert decision.risk_level == "low"
    assert decision.distraction is True
    assert decision.score if hasattr(decision, "score") else True  # 保持接口兼容


def test_scenario_summary_contract_fields(replays):
    summary = summarize_frames([])
    for key in ("frames", "durationMs", "maxPerclos30s", "maxPerclos60s", "maxClosedDurationMs", "maxYawnCount60s", "maxMar", "maxPitch"):
        assert key in summary
