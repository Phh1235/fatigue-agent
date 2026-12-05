"""8 个工具的真实实现（SQLite 查询 / 演示数据集 / 审计落库 / 报告生成）。

约束：
- 工具不直接判级，只读写数据；
- 写工具幂等由 registry 的 params_digest 审计实现；
- 不真实播报/不真实发送短信，演示环境只记录动作与审计（文档写明）。
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Disposal, Event
from app.tools.registry import ToolError
from app.utils import iso_local, to_utc_naive, utc_now

MAX_ROWS = 50


def _parse_at(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return to_utc_naive(datetime.fromisoformat(str(value).replace("Z", "+00:00")))
    except ValueError as exc:
        raise ToolError(f"时间格式不正确：{value}") from exc


def _event_or_none(session: Session, event_id: str) -> Event | None:
    return session.scalar(select(Event).where(Event.event_id == event_id))


# ---------------------------------------------------------------- read tools
def query_trip_context(session: Session, params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    trip_id = params.get("trip_id")
    vin = params.get("vin")
    at = _parse_at(params.get("at"))
    stmt = select(Event)
    if trip_id:
        stmt = stmt.where(Event.trip_id == trip_id)
    if vin:
        stmt = stmt.where(Event.vin == vin)
    if at is not None:
        stmt = stmt.where(Event.ts <= at)
    stmt = stmt.order_by(Event.ts.desc()).limit(MAX_ROWS)
    events = list(session.scalars(stmt).all())
    by_risk = {"high": 0, "medium": 0, "low": 0}
    for event in events:
        by_risk[event.risk_level] = by_risk.get(event.risk_level, 0) + 1
    latest = events[0] if events else None
    return {
        "tripId": trip_id or (latest.trip_id if latest else None),
        "vin": vin or (latest.vin if latest else None),
        "eventCount": len(events),
        "byRisk": by_risk,
        "latestEvent": latest.to_dict() if latest else None,
        "recentEvents": [e.to_dict() for e in events[:5]],
        "note": "无事件记录（尚未收到该行程/车辆的事件）" if not events else "",
    }


def query_nearby_service_area(session: Session, params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    path = get_settings().service_areas_path
    with open(path, encoding="utf-8") as fh:
        dataset = json.load(fh)
    radius = float(params.get("radius_km", 20))
    wanted = list(params.get("facilities") or [])
    areas = []
    for area in dataset.get("areas", []):
        if float(area.get("distance_km", 1e9)) > radius:
            continue
        if wanted and not all(f in area.get("facilities", []) for f in wanted):
            continue
        areas.append(
            {
                "id": area["id"],
                "name": area["name"],
                "road": area["road"],
                "direction": area["direction"],
                "distanceKm": area["distance_km"],
                "facilities": area["facilities"],
                "open24h": area["open24h"],
            }
        )
    areas.sort(key=lambda a: a["distanceKm"])
    return {
        "radiusKm": radius,
        "count": len(areas),
        "areas": areas[:3],
        "datasetNote": dataset.get("note", ""),
        "note": "" if areas else f"{radius} 公里内没有符合设施条件的服务区",
    }


def query_driver_history(session: Session, params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    vin = params.get("vin")
    driver_id = params.get("driver_id")
    days = int(params.get("days", 30))
    if not vin and not driver_id:
        raise ToolError("query_driver_history 需要 vin 或 driver_id")
    cutoff = utc_now().replace(tzinfo=None) - timedelta(days=days)
    stmt = select(Event).where(Event.ts >= cutoff)
    if vin:
        stmt = stmt.where(Event.vin == vin)
    else:
        # 演示数据没有司机-车辆映射表：driver_id 按 vin 前缀匹配，匹配不到如实返回空
        stmt = stmt.where(Event.vin.like(f"{str(driver_id)[:6]}%"))
    events = list(session.scalars(stmt.order_by(Event.ts.desc()).limit(200)).all())
    if driver_id and not vin and not events:
        return {
            "driverId": driver_id,
            "days": days,
            "totalEvents": 0,
            "byRisk": {"high": 0, "medium": 0, "low": 0},
            "note": "演示数据未维护司机-车辆映射，按 driver_id 未匹配到事件；请用 vin 查询。",
        }
    by_risk = {"high": 0, "medium": 0, "low": 0}
    max_perclos = 0.0
    reason_counter: dict[str, int] = {}
    for event in events:
        by_risk[event.risk_level] = by_risk.get(event.risk_level, 0) + 1
        max_perclos = max(max_perclos, float(event.features.get("perclos30s", 0.0) or 0.0))
        for reason in event.reasons:
            key = str(reason).split("（")[0][:40]
            reason_counter[key] = reason_counter.get(key, 0) + 1
    return {
        "vin": vin,
        "driverId": driver_id,
        "days": days,
        "totalEvents": len(events),
        "byRisk": by_risk,
        "maxPerclos30s": round(max_perclos, 3),
        "topReasons": [
            {"reason": k, "count": v}
            for k, v in sorted(reason_counter.items(), key=lambda kv: kv[1], reverse=True)[:3]
        ],
        "lastEventAt": iso_local(events[0].ts) if events else None,
        "note": "" if events else "查询窗口内没有疲劳事件记录。",
    }


# --------------------------------------------------------------- write tools
def send_voice_alert(session: Session, params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    level = params["level"]
    content = params.get("content") or {
        "high": "检测到高危疲劳，请立即就近安全停车休息。",
        "medium": "检测到疲劳迹象，建议尽快到服务区休息。",
    }[level]
    return {
        "delivered": True,
        "channel": "vehicle_voice",
        "vin": params["vin"],
        "level": level,
        "content": content,
        "demoNote": "演示环境仅记录告警动作与审计，不真实驱动车机语音。",
    }


def recommend_rest(session: Session, params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    near = query_nearby_service_area(session, {"radius_km": 30}, ctx)
    nearest = near["areas"][0] if near["areas"] else None
    location = params.get("location") or (
        f"{nearest['name']}（{nearest['distanceKm']} 公里，{nearest['road']} {nearest['direction']}）" if nearest else "最近的可安全停车地点"
    )
    options = list(params.get("options") or ["服务区休息", "咖啡因暂缓"])
    return {
        "vin": params["vin"],
        "location": location,
        "options": options,
        "plan": [
            {"action": "服务区休息", "detail": f"建议前往 {location}，休息 20 分钟以上"},
            {"action": "咖啡因暂缓", "detail": "咖啡因只能短时缓解困意，不能替代睡眠休息"},
        ],
        "serviceArea": nearest,
        "demoNote": "服务区距离来自演示静态数据，未接入实时定位/导航。",
    }


def notify_emergency_contact(session: Session, params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "notified": True,
        "vin": params["vin"],
        "contact": params.get("contact") or "紧急联系人（演示）",
        "reason": params["reason"],
        "channel": "sms_demo",
        "demoNote": "演示环境仅记录通知动作与审计，不真实发送短信。",
    }


def save_disposal_record(session: Session, params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    event_id = params["event_id"]
    event = _event_or_none(session, event_id)
    if event is None:
        raise ToolError(f"事件不存在，无法保存处置记录：{event_id}")
    branch = params["branch"]
    actions = list(params.get("actions") or [])
    outcome = params.get("outcome") or ""
    disposal = session.scalar(select(Disposal).where(Disposal.event_id == event_id))
    if disposal is None:
        disposal = Disposal(event_id=event_id, branch=branch, status="SAVED")
        session.add(disposal)
        session.flush()
    if branch:
        disposal.branch = branch
    merged = disposal.actions
    known = {json.dumps(a, ensure_ascii=False, sort_keys=True) for a in merged}
    for action in actions:
        key = json.dumps(action, ensure_ascii=False, sort_keys=True)
        if key not in known:
            merged.append(action)
            known.add(key)
    disposal.actions_json = json.dumps(merged, ensure_ascii=False)
    if outcome:
        if outcome in ("CLOSED", "WAITING", "ESCALATED", "SILENT", "SAVED", "SUPPRESSED"):
            disposal.status = outcome
    disposal.updated_at = utc_now().replace(tzinfo=None)
    session.flush()
    return {
        "saved": True,
        "eventId": event_id,
        "tripId": event.trip_id,
        "branch": disposal.branch,
        "status": disposal.status,
        "actionCount": len(merged),
    }


def generate_trip_report(session: Session, params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    from app.services.report_service import generate_report

    trip_id = params["trip_id"]
    report = generate_report(session, trip_id, use_llm=False)
    if report is None:
        raise ToolError(f"行程不存在或没有事件，无法生成报告：{trip_id}")
    return {
        "tripId": report["tripId"],
        "reportId": report["reportId"],
        "riskLevel": report["stats"]["riskLevel"],
        "numberCheckPassed": bool(report["numberCheck"]["passed"]),
        "narrativeLength": len(report["narrative"]),
    }


IMPLEMENTATIONS: dict[str, Any] = {
    "query_trip_context": query_trip_context,
    "query_nearby_service_area": query_nearby_service_area,
    "query_driver_history": query_driver_history,
    "send_voice_alert": send_voice_alert,
    "recommend_rest": recommend_rest,
    "notify_emergency_contact": notify_emergency_contact,
    "save_disposal_record": save_disposal_record,
    "generate_trip_report": generate_trip_report,
}
