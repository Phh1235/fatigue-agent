"""风险判级引擎：只解释 config/risk_rules.yaml，代码里没有写死的判级 if-else。

口径（契约 §4）：
- 所有窗口按秒/毫秒，来自特征端按时间戳计算；
- 阈值/上下文修正/权重全部来自 YAML；
- riskScore 是确定性公式：Σ weight_i * clamp(value_i / normalizer_i, 0, 1)，取整 0-100；
- 分心（低头 pitch>阈值）只标记并参与「市区低速分心提级」，不计入疲劳高分公式。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from app.config import BASE_DIR, get_settings
from app.utils import clamp, parse_local_hour

RISK_LEVELS: tuple[str, ...] = ("low", "medium", "high")


@dataclass
class RiskDecision:
    risk_level: str
    risk_score: int
    reasons: list[str]
    adjustments: list[str] = field(default_factory=list)
    distraction: bool = False
    effective_thresholds: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "riskLevel": self.risk_level,
            "riskScore": self.risk_score,
            "reasons": list(self.reasons),
            "adjustments": list(self.adjustments),
            "distraction": self.distraction,
            "effectiveThresholds": self.effective_thresholds,
        }


def load_rules(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else Path(get_settings().rules_path)
    if not target.exists():
        raise FileNotFoundError(f"规则表不存在：{target}")
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("risk_rules.yaml 顶层必须是 mapping")
    for key in ("windows", "thresholds", "scoring"):
        if key not in data:
            raise ValueError(f"risk_rules.yaml 缺少 {key}")
    return data


class RulesEngine:
    """解释规则表。线程内无状态（除 rules 只读副本），可安全复用。"""

    def __init__(self, rules: dict[str, Any]) -> None:
        self.rules = copy.deepcopy(rules)

    # -- 构造 -----------------------------------------------------------
    @classmethod
    def from_path(cls, path: str | Path | None = None) -> "RulesEngine":
        return cls(load_rules(path))

    # -- 条件解释 -------------------------------------------------------
    @staticmethod
    def _condition_met(when: dict[str, Any], context: dict[str, Any]) -> bool:
        """解释 YAML 中的 when 条件（通用谓词，不为某条规则写死逻辑）。"""
        hour = parse_local_hour(context.get("localTime", "00:00"))
        if "roadType" in when:
            allowed = when["roadType"]
            allowed_list = [allowed] if isinstance(allowed, str) else list(allowed)
            if context.get("roadType") not in allowed_list:
                return False
        if "localHourIn" in when:
            start, end = (int(v) for v in when["localHourIn"])
            if start <= end:
                if not (start <= hour < end):
                    return False
            elif not (hour >= start or hour < end):  # 跨零点窗口，如 [22, 5)
                return False
        if "continuousDriveMinBelow" in when:
            if float(context.get("continuousDriveMin", 0)) >= float(when["continuousDriveMinBelow"]):
                return False
        if "speedKphBelow" in when:
            if float(context.get("speedKph", 0)) >= float(when["speedKphBelow"]):
                return False
        return True

    # -- 评分 -----------------------------------------------------------
    def _score(self, features: dict[str, Any]) -> int:
        scoring = self.rules["scoring"]
        weights: dict[str, float] = scoring["weights"]
        normalizers: dict[str, float] = scoring["normalizers"]
        total = 0.0
        for metric, weight in weights.items():
            value = float(features.get(metric, 0) or 0)
            normalizer = float(normalizers.get(metric, 1) or 1)
            total += float(weight) * clamp(value / normalizer, 0.0, 1.0)
        return int(round(clamp(total, 0.0, 100.0)))

    # -- 判级 -----------------------------------------------------------
    def evaluate(self, features: dict[str, Any], context: dict[str, Any]) -> RiskDecision:
        windows = self.rules["windows"]
        thresholds = self.rules["thresholds"]
        adjustments: list[str] = []
        reasons: list[str] = []
        perclos_scale = 1.0
        downgrade_one_level = False
        upgrade_on_distraction = False

        for name, rule in (self.rules.get("context_adjust") or {}).items():
            when = rule.get("when") or {}
            if not self._condition_met(when, context):
                continue
            effects = rule.get("effects") or {}
            if "perclos_scale" in effects:
                perclos_scale *= float(effects["perclos_scale"])
                adjustments.append(
                    f"{rule.get('description', name)}(perclos_scale={float(effects['perclos_scale']):.2f})"
                )
            if effects.get("downgrade_one_level"):
                downgrade_one_level = True
            if effects.get("upgrade_on_distraction"):
                upgrade_on_distraction = True

        head_pose = features.get("headPose") or {}
        pitch = head_pose.get("pitch")
        distraction_cfg = self.rules.get("distraction") or {}
        pitch_threshold = float(distraction_cfg.get("pitchDeg", 25.0))
        distraction = pitch is not None and float(pitch) >= pitch_threshold

        perclos30 = float(features.get("perclos30s", 0) or 0)
        perclos60 = float(features.get("perclos60s", 0) or 0)
        closed_ms = int(features.get("closedDurationMs", 0) or 0)
        yawn = int(features.get("yawnCount60s", 0) or 0)

        high_cfg = thresholds.get("high") or {}
        medium_cfg = thresholds.get("medium") or {}
        eff_high = {
            "perclos30s": float(high_cfg.get("perclos30s", 0.5)) * perclos_scale,
            "closedDurationMs": float(high_cfg.get("closedDurationMs", 3000)),
        }
        eff_medium = {
            "perclos30s": float(medium_cfg.get("perclos30s", 0.3)) * perclos_scale,
            "yawnCount60s": float(medium_cfg.get("yawnCount60s", 3)),
            "perclos60s": float(medium_cfg.get("perclos60s", 0.15)) * perclos_scale,
        }

        hits_high: list[str] = []
        if perclos30 >= eff_high["perclos30s"]:
            hits_high.append(f"PERCLOS30s={perclos30:.3f} ≥ 高危阈值 {eff_high['perclos30s']:.3f}")
        if closed_ms >= eff_high["closedDurationMs"]:
            hits_high.append(f"连续闭眼 {closed_ms}ms ≥ 高危阈值 {eff_high['closedDurationMs']:.0f}ms")

        hits_medium: list[str] = []
        if perclos30 >= eff_medium["perclos30s"]:
            hits_medium.append(f"PERCLOS30s={perclos30:.3f} ≥ 中度阈值 {eff_medium['perclos30s']:.3f}")
        if yawn >= eff_medium["yawnCount60s"]:
            hits_medium.append(f"60s 内哈欠 {yawn} 次 ≥ 中度阈值 {eff_medium['yawnCount60s']:.0f} 次")
        if perclos60 >= eff_medium["perclos60s"]:
            hits_medium.append(f"PERCLOS60s={perclos60:.3f} ≥ 中度阈值 {eff_medium['perclos60s']:.3f}")

        if hits_high:
            baseline = "high"
            reasons.extend(hits_high)
        elif hits_medium:
            baseline = "medium"
            reasons.extend(hits_medium)
        else:
            baseline = "low"
            reasons.append(
                f"未命中中/高危阈值（PERCLOS30s={perclos30:.3f}，连续闭眼 {closed_ms}ms，60s 哈欠 {yawn} 次）"
            )

        if distraction:
            reasons.append(f"头部 pitch={float(pitch):.1f}° ≥ {pitch_threshold:.0f}°（低头分心，不计入疲劳高分）")

        level_index = RISK_LEVELS.index(baseline)
        if downgrade_one_level and not distraction:
            level_index = max(0, level_index - 1)
            adjustments.append("市区低速(<30km/h)：风险降一档")
        if upgrade_on_distraction and distraction:
            level_index = min(len(RISK_LEVELS) - 1, level_index + 1)
            adjustments.append("市区低速且低头分心：风险提级")

        final_level = RISK_LEVELS[level_index]
        score = self._score(features)
        return RiskDecision(
            risk_level=final_level,
            risk_score=score,
            reasons=reasons,
            adjustments=adjustments,
            distraction=distraction,
            effective_thresholds={
                "perclos30s_high": round(eff_high["perclos30s"], 4),
                "closedDurationMs_high": eff_high["closedDurationMs"],
                "perclos30s_medium": round(eff_medium["perclos30s"], 4),
                "perclos60s_medium": round(eff_medium["perclos60s"], 4),
                "yawnCount60s_medium": eff_medium["yawnCount60s"],
                "perclos_scale": round(perclos_scale, 4),
            },
        )

    # -- 冷却/超时参数（避免各服务重复读表） ------------------------------
    def cooldown_minutes(self) -> int:
        return int((self.rules.get("cooldown") or {}).get("same_vin_risk_minutes", 5))

    def await_seconds(self) -> int:
        return int((self.rules.get("timeout") or {}).get("await_seconds", 30))


@lru_cache(maxsize=1)
def get_rules_engine() -> RulesEngine:
    return RulesEngine.from_path()


def reset_rules_cache() -> None:
    get_rules_engine.cache_clear()
