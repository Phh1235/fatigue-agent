"""行程报告：SQL 统计 → 叙事（模板 / LLM）→ 数字校验（失败重写≤2 → 回退模板）→ 幂等落库。

核心约束：叙事中出现的每个数字都必须能在 stats 中找到（容忍格式化变体），
LLM 只负责措辞，不允许编造事件或数据。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Disposal, Event, TripReport
from app.tools.llm_router import llm_complete
from app.utils import iso_local, utc_now

REPORT_VERSION = "1.0"
MAX_REWRITES = 2

# 需要先剔除的数字形态：日期、时间、事件/报告/行程 id
_STRIP_PATTERNS = (
    re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2})?"),
    re.compile(r"\d{4}-\d{2}-\d{2}"),
    re.compile(r"\d{2}:\d{2}(?::\d{2})?"),
    re.compile(r"\b(?:RPT|EVT|EVENT|T)[A-Za-z0-9_\-]{3,}\b", re.I),
    re.compile(r"\b[A-Z]{3,}[A-Za-z0-9_\-]{3,}\b"),
)
_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")

_RISK_LABELS = {"high": "高", "medium": "中", "low": "低"}
_REASON_LABELS = (
    ("perclos", "PERCLOS 超标"),
    ("闭眼", "连续闭眼时长超标"),
    ("哈欠", "哈欠次数超标"),
    ("pitch", "低头分心"),
    ("头部", "低头分心"),
    ("分心", "低头分心"),
)


class ReportNotFoundError(LookupError):
    pass


def _reason_label(reason: str) -> str:
    text = str(reason)
    lowered = text.lower()
    for key, label in _REASON_LABELS:
        if key in lowered:
            return label
    return "疲劳特征异常"


def _collect_numbers(value: Any, out: set[float]) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        number = float(value)
        out.add(number)
        out.add(round(number, 1))
        out.add(round(number, 2))
        out.add(round(number, 0))
        if 0.0 <= number <= 1.0:
            out.add(round(number * 100, 1))
            out.add(round(number * 100, 0))
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_numbers(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_numbers(item, out)


def build_stats(session: Session, trip_id: str) -> dict[str, Any] | None:
    events = list(
        session.scalars(select(Event).where(Event.trip_id == trip_id).order_by(Event.ts.asc())).all()
    )
    if not events:
        return None
    by_risk = {"high": 0, "medium": 0, "low": 0}
    max_perclos = 0.0
    max_closed = 0
    max_yawn = 0
    speeds: list[float] = []
    max_continuous = 0
    reason_counter: dict[str, int] = {}
    high_events: list[dict[str, Any]] = []
    for event in events:
        by_risk[event.risk_level] = by_risk.get(event.risk_level, 0) + 1
        features = event.features
        context = event.context
        max_perclos = max(max_perclos, float(features.get("perclos30s", 0.0) or 0.0))
        max_closed = max(max_closed, int(features.get("closedDurationMs", 0) or 0))
        max_yawn = max(max_yawn, int(features.get("yawnCount60s", 0) or 0))
        if context.get("speedKph") is not None:
            speeds.append(float(context["speedKph"]))
        max_continuous = max(max_continuous, int(context.get("continuousDriveMin", 0) or 0))
        for reason in event.reasons:
            label = _reason_label(reason)
            reason_counter[label] = reason_counter.get(label, 0) + 1
        if event.risk_level == "high":
            high_events.append(
                {
                    "eventId": event.event_id,
                    "timestamp": iso_local(event.ts),
                    "riskScore": event.risk_score,
                    "reasons": event.reasons,
                }
            )
    first, last = events[0], events[-1]
    duration_min = round(max(0.0, (last.ts - first.ts).total_seconds() / 60.0), 1)
    if by_risk["high"]:
        overall = "high"
    elif by_risk["medium"]:
        overall = "medium"
    else:
        overall = "low"
    disposals = list(
        session.scalars(
            select(Disposal).where(Disposal.event_id.in_([e.event_id for e in events]))
        ).all()
    )
    branch_counter = {"silent": 0, "advise_rest": 0, "escalate": 0}
    suppressed = 0
    for disposal in disposals:
        branch_counter[disposal.branch] = branch_counter.get(disposal.branch, 0) + 1
        if disposal.suppressed:
            suppressed += 1
    stats: dict[str, Any] = {
        "tripId": trip_id,
        "vin": first.vin,
        "riskLevel": overall,
        "eventCount": len(events),
        "byRisk": by_risk,
        "maxPerclos30s": round(max_perclos, 3),
        "maxClosedDurationMs": int(max_closed),
        "maxYawnCount60s": int(max_yawn),
        "avgSpeedKph": round(sum(speeds) / len(speeds), 1) if speeds else 0.0,
        "maxContinuousDriveMin": int(max_continuous),
        "durationMin": duration_min,
        "highRiskTimes": [iso_local(e.ts) for e in events if e.risk_level == "high"][:5],
        "topReasons": [
            {"reason": reason, "count": count}
            for reason, count in sorted(reason_counter.items(), key=lambda kv: kv[1], reverse=True)[:3]
        ],
        "disposals": {**branch_counter, "suppressed": suppressed},
        "firstEventAt": iso_local(first.ts),
        "lastEventAt": iso_local(last.ts),
        "generatedAt": iso_local(utc_now().replace(tzinfo=None)),
        "reportVersion": REPORT_VERSION,
    }
    return stats


def evidence_for(session: Session, trip_id: str, stats: dict[str, Any]) -> dict[str, Any]:
    events = list(
        session.scalars(select(Event).where(Event.trip_id == trip_id).order_by(Event.ts.asc())).all()
    )
    return {
        "tripId": trip_id,
        "source": "events / disposals 表 SQL 统计（非模型生成）",
        "eventIds": [event.event_id for event in events],
        "highRiskEvents": [
            {
                "eventId": event.event_id,
                "timestamp": iso_local(event.ts),
                "riskScore": event.risk_score,
                "reasons": event.reasons,
            }
            for event in events
            if event.risk_level == "high"
        ],
        "statsVersion": REPORT_VERSION,
        "generatedAt": stats["generatedAt"],
    }


def template_narrative(stats: dict[str, Any]) -> str:
    risk = _RISK_LABELS.get(stats["riskLevel"], "低")
    parts = [
        f"【行程 {stats['tripId']} 疲劳风险报告】综合风险等级：{risk}风险。",
        (
            f"本行程共记录 {stats['eventCount']} 起疲劳事件（高危 {stats['byRisk']['high']} 起、"
            f"中危 {stats['byRisk']['medium']} 起、低危 {stats['byRisk']['low']} 起），"
            f"行程时长约 {stats['durationMin']} 分钟，平均车速 {stats['avgSpeedKph']} 公里/小时，"
            f"最高连续驾驶 {stats['maxContinuousDriveMin']} 分钟。"
        ),
        (
            f"体征峰值：PERCLOS30s 最高 {stats['maxPerclos30s']}，"
            f"最长连续闭眼 {stats['maxClosedDurationMs']} 毫秒，"
            f"分钟级哈欠次数最多 {stats['maxYawnCount60s']} 次。"
        ),
    ]
    if stats["topReasons"]:
        reasons = "；".join(f"{item['reason']}（{item['count']} 次）" for item in stats["topReasons"])
        parts.append(f"主要触发原因：{reasons}。")
    parts.append(
        f"处置情况：休息提醒 {stats['disposals']['advise_rest']} 次，"
        f"高危升级 {stats['disposals']['escalate']} 次，仅记录 {stats['disposals']['silent']} 次，"
        f"冷却抑制 {stats['disposals']['suppressed']} 次。"
    )
    if stats["riskLevel"] == "high":
        parts.append("建议：立即安全停车休息，待状态恢复后再继续驾驶；若无法停车，请打开双闪并尽快驶入服务区。")
    elif stats["riskLevel"] == "medium":
        parts.append("建议：尽快在下一个服务区休息，避免连续长时间驾驶。")
    else:
        parts.append("建议：保持规律休息，注意夜间与长途驾驶时段的疲劳累积。")
    return "".join(parts)


def allowed_numbers(stats: dict[str, Any]) -> set[float]:
    numbers: set[float] = set()
    _collect_numbers(stats, numbers)
    # 常用换算：分钟↔小时、百分比
    minutes = float(stats.get("durationMin") or 0.0)
    numbers.add(round(minutes / 60.0, 1))
    numbers.add(round(minutes / 60.0, 2))
    numbers.add(round(minutes))
    return numbers


def _extract_numbers(text: str) -> list[tuple[str, float]]:
    cleaned = text
    for pattern in _STRIP_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    found = []
    for match in _NUMBER_RE.finditer(cleaned):
        token = match.group(0)
        try:
            found.append((token, float(token)))
        except ValueError:
            continue
    return found


def validate_report_numbers(narrative: str, stats: dict[str, Any]) -> dict[str, Any]:
    """叙事中每个数字都必须在 stats 里（含常见格式化/换算变体），返回校验结果。"""
    allowed = allowed_numbers(stats)
    violations = []
    numbers = _extract_numbers(narrative)
    for token, value in numbers:
        matched = False
        for candidate in allowed:
            if abs(value - candidate) <= 0.011:
                matched = True
                break
            if candidate != 0 and abs(value - candidate) / max(abs(candidate), 1e-9) <= 0.001:
                matched = True
                break
        if not matched:
            violations.append({"token": token, "value": value})
    return {
        "passed": not violations,
        "checkedNumbers": len(numbers),
        "violations": violations,
        "allowedCount": len(allowed),
        "reportVersion": REPORT_VERSION,
    }


def _llm_messages(stats: dict[str, Any], evidence: dict[str, Any], feedback: str | None = None) -> list[dict[str, str]]:
    system = (
        "你是驾驶疲劳风险报告撰写助手。只能使用用户给出的统计 JSON 中的数字，"
        "不得编造事件、时间、地点或统计之外的数字；不要写无法验证的精度或准确率。"
        "输出 150-250 字中文报告，包含：综合风险、事件次数与等级分布、体征峰值、主要触发原因、处置情况、建议。"
        "如果收到校验失败反馈，请只修正数字，不要新增信息。"
    )
    user = json.dumps({"stats": stats, "evidenceEventIds": evidence.get("eventIds", [])[:10]}, ensure_ascii=False)
    if feedback:
        user += f"\n\n上一次输出存在统计之外的数字：{feedback}。请重写，保证所有数字来自 stats。"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _generate_narrative(
    stats: dict[str, Any], evidence: dict[str, Any], use_llm: bool
) -> tuple[str, dict[str, Any]]:
    template = template_narrative(stats)
    check = validate_report_numbers(template, stats)
    result = {
        "passed": check["passed"],
        "violations": check["violations"],
        "rewrites": 0,
        "fallback": False,
        "narrativeSource": "template",
        "checkedNumbers": check["checkedNumbers"],
        "reportVersion": REPORT_VERSION,
    }
    if not use_llm:
        return template, result
    settings = get_settings()
    if not settings.llm_active:
        result["note"] = "LLM 未启用，使用模板叙事"
        return template, result
    feedback: str | None = None
    for attempt in range(MAX_REWRITES + 1):
        try:
            response = llm_complete(
                _llm_messages(stats, evidence, feedback),
                temperature=0.2,
                max_tokens=600,
            )
            narrative = (response.get("content") or "").strip()
        except Exception as exc:  # noqa: BLE001 - LLM 失败回退模板
            result.update({"rewrites": attempt, "fallback": True, "error": str(exc)})
            return template, result
        if not narrative:
            feedback = "空文本"
            continue
        check = validate_report_numbers(narrative, stats)
        if check["passed"]:
            result.update(
                {
                    "passed": True,
                    "violations": [],
                    "rewrites": attempt,
                    "fallback": False,
                    "narrativeSource": "llm",
                    "checkedNumbers": check["checkedNumbers"],
                }
            )
            return narrative, result
        feedback = "、".join(str(v["token"]) for v in check["violations"][:8])
        result.update({"rewrites": attempt + 1, "violations": check["violations"]})
    result["fallback"] = True
    result["narrativeSource"] = "template"
    return template, result


def generate_report(
    session: Session,
    trip_id: str,
    *,
    use_llm: bool | None = None,
    force: bool = True,
) -> dict[str, Any] | None:
    existing = session.scalar(select(TripReport).where(TripReport.trip_id == trip_id))
    if existing is not None and not force:
        return existing.to_dict()
    stats = build_stats(session, trip_id)
    if stats is None:
        return None
    if use_llm is None:
        use_llm = get_settings().llm_active
    evidence = evidence_for(session, trip_id, stats)
    narrative, number_check = _generate_narrative(stats, evidence, bool(use_llm))
    if existing is None:
        existing = TripReport(trip_id=trip_id)
        session.add(existing)
    now = utc_now().replace(tzinfo=None)
    existing.stats_json = json.dumps(stats, ensure_ascii=False, default=str)
    existing.narrative = narrative
    existing.number_check_json = json.dumps(number_check, ensure_ascii=False)
    existing.evidence_json = json.dumps(evidence, ensure_ascii=False, default=str)
    existing.created_at = existing.created_at or now
    existing.updated_at = now
    session.commit()
    return existing.to_dict()


def get_report(session: Session, trip_id: str) -> dict[str, Any]:
    report = session.scalar(select(TripReport).where(TripReport.trip_id == trip_id))
    if report is None:
        raise ReportNotFoundError(f"行程 {trip_id} 还没有报告，请先 POST /trips/{trip_id}/report 生成")
    return report.to_dict()
