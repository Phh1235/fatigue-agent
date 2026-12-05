"""升级与冷却辅助：跨事件维度的「5 分钟内同车同风险只推一次 / 高危只升级一次」。"""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Disposal, Event
from app.risk.rules_engine import get_rules_engine
from app.utils import utc_now

BRANCH_BY_RISK = {"low": "silent", "medium": "advise_rest", "high": "escalate"}


def branch_for_risk(risk_level: str) -> str:
    return BRANCH_BY_RISK.get(risk_level, "silent")


def cooldown_minutes() -> int:
    return int(get_rules_engine().cooldown_minutes())


def await_seconds() -> int:
    return int(get_rules_engine().await_seconds())


def _window_start(minutes: int) -> datetime:
    return utc_now().replace(tzinfo=None) - timedelta(minutes=minutes)


def recent_advise_push(
    session: Session,
    vin: str,
    risk_level: str,
    *,
    exclude_event_id: str | None = None,
) -> Disposal | None:
    """同 vin + 同风险等级、冷却窗口内已真实推送过的处置（用于抑制重复打扰）。"""
    stmt = (
        select(Disposal)
        .join(Event, Event.event_id == Disposal.event_id)
        .where(
            Event.vin == vin,
            Event.risk_level == risk_level,
            Disposal.suppressed.is_(False),
            Disposal.status.in_(("WAITING", "CLOSED", "ESCALATED")),
            Disposal.created_at >= _window_start(cooldown_minutes()),
        )
        .order_by(Disposal.id.desc())
    )
    if exclude_event_id:
        stmt = stmt.where(Disposal.event_id != exclude_event_id)
    return session.scalars(stmt.limit(1)).first()


def recent_escalation(
    session: Session,
    vin: str,
    *,
    exclude_event_id: str | None = None,
) -> Disposal | None:
    """冷却窗口内同一辆车是否已经升级过（高危同窗只升级一次）。"""
    stmt = (
        select(Disposal)
        .join(Event, Event.event_id == Disposal.event_id)
        .where(
            Event.vin == vin,
            Disposal.branch == "escalate",
            Disposal.escalated_at.is_not(None),
            Disposal.suppressed.is_(False),
            Disposal.created_at >= _window_start(cooldown_minutes()),
        )
        .order_by(Disposal.id.desc())
    )
    if exclude_event_id:
        stmt = stmt.where(Disposal.event_id != exclude_event_id)
    return session.scalars(stmt.limit(1)).first()
