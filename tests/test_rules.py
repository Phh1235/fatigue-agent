"""YAML 决策表边界/上下文修正/可追溯 reasons/score 单调（禁止代码硬编码判级）。"""

from __future__ import annotations

from pathlib import Path

import yaml

from app.risk.rules_engine import get_rules_engine, load_rules

RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "risk_rules.yaml"


def _features(**overrides):
    base = {
        "ear": 0.30,
        "earLeft": 0.30,
        "earRight": 0.30,
        "mar": 0.2,
        "perclos30s": 0.0,
        "perclos60s": 0.0,
        "closedDurationMs": 0,
        "yawnCount60s": 0,
        "headPose": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        "gazeOffset": 0.0,
    }
    base.update(overrides)
    return base


def _context(**overrides):
    base = {
        "speedKph": 100,
        "continuousDriveMin": 120,
        "localTime": "12:00",
        "roadType": "highway",
        "weather": "clear",
    }
    base.update(overrides)
    return base


def test_yaml_has_contract_keys():
    rules = load_rules()
    assert rules["version"]
    assert rules["windows"]["perclos_short_s"] == 30
    assert rules["windows"]["perclos_long_s"] == 60
    assert rules["thresholds"]["high"]["perclos30s"] == 0.50
    assert rules["thresholds"]["high"]["closedDurationMs"] == 3000
    assert rules["thresholds"]["medium"]["perclos30s"] == 0.30
    assert rules["thresholds"]["medium"]["yawnCount60s"] == 3
    assert rules["cooldown"]["same_vin_risk_minutes"] == 5
    assert rules["timeout"]["await_seconds"] == 30
    assert rules["timeout"]["escalate_only_once"] is True
    engine = get_rules_engine()
    assert engine.cooldown_minutes() == 5
    assert engine.await_seconds() == 30


def test_high_boundaries_inclusive():
    engine = get_rules_engine()
    assert engine.evaluate(_features(perclos30s=0.50), _context()).risk_level == "high"
    assert engine.evaluate(_features(perclos30s=0.499), _context()).risk_level == "medium"
    assert engine.evaluate(_features(closedDurationMs=3000), _context()).risk_level == "high"
    assert engine.evaluate(_features(closedDurationMs=2999), _context()).risk_level == "low"
    assert engine.evaluate(_features(perclos60s=0.15), _context()).risk_level == "medium"
    assert engine.evaluate(_features(yawnCount60s=3), _context()).risk_level == "medium"
    assert engine.evaluate(_features(yawnCount60s=2), _context()).risk_level == "low"


def test_reasons_are_traceable_to_features():
    engine = get_rules_engine()
    decision = engine.evaluate(_features(perclos30s=0.62, closedDurationMs=4200), _context())
    joined = "；".join(decision.reasons)
    assert "PERCLOS" in joined
    assert "0.62" in joined or "0.620" in joined
    assert "闭眼" in joined
    assert all(isinstance(reason, str) and reason for reason in decision.reasons)


def test_highway_night_scales_perclos_threshold():
    engine = get_rules_engine()
    night = _context(localTime="23:30", roadType="highway")
    assert engine.evaluate(_features(perclos30s=0.44), night).risk_level == "high"
    assert engine.evaluate(_features(perclos30s=0.40), night).risk_level == "medium"
    day = _context(localTime="12:00")
    assert engine.evaluate(_features(perclos30s=0.44), day).risk_level == "medium"
    # 22:00-05:00 跨零点都算夜间
    assert engine.evaluate(_features(perclos30s=0.44), _context(localTime="03:00")).risk_level == "high"


def test_newly_on_highway_scales_threshold_up():
    engine = get_rules_engine()
    fresh = _context(continuousDriveMin=20)
    assert engine.evaluate(_features(perclos30s=0.55), fresh).risk_level == "high"
    assert engine.evaluate(_features(perclos30s=0.52), fresh).risk_level == "medium"


def test_urban_low_speed_downgrades_and_distraction_upgrades():
    engine = get_rules_engine()
    urban = _context(roadType="urban", speedKph=20)
    assert engine.evaluate(_features(perclos30s=0.35), urban).risk_level == "low"
    distracted = _features(perclos30s=0.35, headPose={"pitch": 32.0, "yaw": 0.0, "roll": 0.0})
    assert engine.evaluate(distracted, urban).risk_level == "high"
    # 其他路况下低速不降档
    assert engine.evaluate(_features(perclos30s=0.35), _context(speedKph=20)).risk_level == "medium"


def test_risk_score_monotonic_and_bounded():
    engine = get_rules_engine()
    scores = [
        engine.evaluate(_features(perclos30s=value), _context()).risk_score
        for value in (0.0, 0.1, 0.2, 0.3, 0.45, 0.5, 0.7, 1.0)
    ]
    assert scores == sorted(scores)
    assert 0 <= min(scores) and max(scores) <= 100
    # 分数是各特征归一化后按 YAML 权重加权：单特征超阈值只贡献自己的权重
    single = engine.evaluate(_features(perclos30s=0.7), _context())
    assert single.risk_level == "high"
    assert single.risk_score == 40
    # 所有特征都达到极端值时总分封顶 100
    extreme = _features(
        perclos30s=1.0,
        perclos60s=1.0,
        closedDurationMs=60000,
        yawnCount60s=10,
    )
    assert engine.evaluate(extreme, _context()).risk_score == 100


def test_yaml_weights_drive_score():
    rules = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    weights = rules["scoring"]["weights"]
    assert abs(sum(weights.values()) - 100) < 1e-6
    decision = get_rules_engine().evaluate(_features(perclos30s=0.5, closedDurationMs=3000), _context())
    expected = int(round(weights["perclos30s"] * min(1.0, 0.5 / rules["scoring"]["normalizers"]["perclos30s"])))
    assert decision.risk_score >= expected
