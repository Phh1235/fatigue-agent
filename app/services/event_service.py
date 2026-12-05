"""事件受理链路：严格校验（由 pydantic 完成）→ 幂等 → 迟到标记 → 判级 → 落库 → 处置图。"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.graph.disposal import run_disposal
from app.models import Disposal, Event, LateEvent
from app.risk.rules_engine import get_rules_engine
from app.schemas import EventIn
from app.services.bus import TOPIC_EVENT_PROCESSED, get_bus
from app.utils import iso_local, to_utc_naive, utc_now

logger = logging.getLogger(__name__)

LATE_PENDING = "LATE_PENDING"


class EventNotFoundError(LookupError):
    pass


class EventConflictError(RuntimeError):
    pass


def _now_naive():
    return utc_now().replace(tzinfo=None)


def resolve_trip_id(session: Session, vin: str, ts_naive) -> str:
    """tripId 缺省生成：同一 vin 2 小时内沿用最近行程，否则按日期 + 序号新建。"""
    last = session.scalars(
        select(Event).where(Event.vin == vin).order_by(Event.ts.desc()).limit(1)
    ).first()
    if last is not None and last.trip_id:
        gap = ts_naive - last.ts
        if timedelta(0) <= gap <= timedelta(hours=2):
            return last.trip_id
    prefix = f"T{ts_naive:%Y%m%d}"
    used = session.scalar(
        select(func.count(func.distinct(Event.trip_id))).where(Event.trip_id.like(f"{prefix}%"))
    )
    return f"{prefix}{int(used or 0) + 1:03d}"


def _disposal_dict(disposal: Disposal | None) -> dict[str, Any]:
    if disposal is None:
        return {
            "branch": "silent",
            "status": "SILENT",
            "deadline": None,
            "alerted": False,
            "suppressed": False,
            "escalatedAt": None,
            "notifyCount": 0,
        }
    actions = disposal.actions
    alerted = any(
        action.get("action") in ("send_voice_alert", "notify_emergency_contact") and action.get("ok")
        for action in actions
    )
    return {
        "branch": disposal.branch,
        "status": disposal.status,
        "deadline": iso_local(disposal.deadline),
        "alerted": bool(alerted or disposal.notify_count > 0),
        "suppressed": bool(disposal.suppressed),
        "escalatedAt": iso_local(disposal.escalated_at),
        "notifyCount": int(disposal.notify_count or 0),
    }


def _load_event(session: Session, event_id: str) -> Event | None:
    return session.scalar(select(Event).where(Event.event_id == event_id))


def _duplicate_response(session: Session, existing: Event, late: bool = False) -> dict[str, Any]:
    disposal = session.scalar(select(Disposal).where(Disposal.event_id == existing.event_id))
    return {
        "eventId": existing.event_id,
        "tripId": existing.trip_id,
        "riskLevel": existing.risk_level,
        "riskScore": existing.risk_score,
        "reasons": existing.reasons,
        "disposition": _disposal_dict(disposal),
        "duplicate": True,
        "late": late,
    }


def _is_late_event(session: Session, event_id: str) -> bool:
    return session.scalar(select(LateEvent.id).where(LateEvent.event_id == event_id)) is not None


def process_event(session: Session, payload: EventIn) -> dict[str, Any]:
    """受理一个事件，返回 EventAcceptedOut 结构（dict）。"""
    settings = get_settings()
    ts_naive = to_utc_naive(payload.timestamp)

    existing = session.scalar(
        select(Event).where(
            (Event.event_id == payload.eventId) | ((Event.vin == payload.vin) & (Event.ts == ts_naive))
        )
    )
    if existing is not None:
        return _duplicate_response(session, existing, _is_late_event(session, existing.event_id))

    now = _now_naive()
    late_seconds = (now - ts_naive).total_seconds()
    is_late = late_seconds > float(settings.late_threshold_seconds)
    trip_id = payload.tripId or resolve_trip_id(session, payload.vin, ts_naive)

    features = payload.features.model_dump()
    context = payload.context.model_dump()
    decision = get_rules_engine().evaluate(features, context)

    event = Event(
        event_id=payload.eventId,
        vin=payload.vin,
        trip_id=trip_id,
        ts=ts_naive,
        features_json=_json(features),
        context_json=_json(context),
        risk_level=decision.risk_level,
        risk_score=int(decision.risk_score),
        reasons_json=_json(decision.reasons),
        created_at=now,
    )
    session.add(event)
    session.flush()

    late = False
    if is_late:
        late = True
        session.add(
            LateEvent(
                event_id=event.event_id,
                arrived_at=now,
                processed=False,
                note=f"到达时间比事件时间晚 {int(late_seconds)} 秒，已落库判级，等待后台补偿（不实时推送）",
            )
        )
        # 迟到事件不实时打扰驾驶员：先标记待补偿，避免过时告警
        disposal = Disposal(
            event_id=event.event_id,
            branch={"low": "silent", "medium": "advise_rest", "high": "escalate"}[decision.risk_level],
            status=LATE_PENDING,
            actions_json=_json([{"action": "late_pending", "detail": "迟到事件先落库，等待后台补偿"}]),
            suppressed=True,
            created_at=now,
            updated_at=now,
        )
        session.add(disposal)
        session.flush()
    else:
        run_disposal(session, event, decision)

    session.flush()
    disposal = session.scalar(select(Disposal).where(Disposal.event_id == event.event_id))
    response = {
        "eventId": event.event_id,
        "tripId": event.trip_id,
        "riskLevel": event.risk_level,
        "riskScore": event.risk_score,
        "reasons": event.reasons,
        "disposition": _disposal_dict(disposal),
        "duplicate": False,
        "late": late,
    }
    session.commit()
    try:
        get_bus().publish(
            TOPIC_EVENT_PROCESSED,
            {
                "eventId": event.event_id,
                "vin": event.vin,
                "tripId": event.trip_id,
                "riskLevel": event.risk_level,
                "riskScore": event.risk_score,
                "late": late,
                "disposition": response["disposition"],
            },
        )
    except Exception:  # noqa: BLE001 - 旁路通知失败不影响受理
        logger.exception("事件处理通知发布失败 event=%s", event.event_id)
    return response


def reply_event(session: Session, event_id: str, reply: str) -> dict[str, Any]:
    """驾驶员回复：resting→CLOSED；continue→保持 WAITING 等超时升级。"""
    event = _load_event(session, event_id)
    if event is None:
        raise EventNotFoundError(f"事件不存在：{event_id}")
    disposal = session.scalar(select(Disposal).where(Disposal.event_id == event_id))
    if disposal is None:
        raise EventConflictError(f"事件 {event_id} 没有处置记录")
    if disposal.status in ("SILENT", "SUPPRESSED", LATE_PENDING):
        raise EventConflictError(f"事件 {event_id} 当前状态（{disposal.status}）不接受回复")
    now = _now_naive()
    actions = disposal.actions
    if reply == "resting":
        disposal.status = "CLOSED"
        disposal.deadline = None
        actions.append({"action": "driver_reply", "reply": "resting", "detail": "驾驶员确认停车休息，处置关闭"})
    elif reply == "continue":
        actions.append(
            {"action": "driver_reply", "reply": "continue", "detail": "驾驶员选择继续驾驶，保持等待，超时将升级"}
        )
    else:
        raise EventConflictError(f"不支持的回复：{reply}")
    disposal.actions_json = _json(actions)
    disposal.updated_at = now
    session.commit()
    return {
        "eventId": event_id,
        "reply": reply,
        "status": disposal.status,
        "deadline": iso_local(disposal.deadline),
    }


def get_events(
    session: Session,
    *,
    vin: str | None = None,
    trip_id: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    stmt = select(Event)
    if vin:
        stmt = stmt.where(Event.vin == vin)
    if trip_id:
        stmt = stmt.where(Event.trip_id == trip_id)
    stmt = stmt.order_by(Event.ts.desc()).limit(max(1, min(limit, 200)))
    return [event.to_dict() for event in session.scalars(stmt).all()]


def get_event(session: Session, event_id: str) -> dict[str, Any]:
    event = _load_event(session, event_id)
    if event is None:
        raise EventNotFoundError(f"事件不存在：{event_id}")
    disposal = session.scalar(select(Disposal).where(Disposal.event_id == event_id))
    data = event.to_dict()
    data["disposition"] = _disposal_dict(disposal)
    return data


def get_trip_events(session: Session, trip_id: str) -> dict[str, Any]:
    events = get_events(session, trip_id=trip_id, limit=200)
    return {"tripId": trip_id, "count": len(events), "events": events}


def _json(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, default=str)
