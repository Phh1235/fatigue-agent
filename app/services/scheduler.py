"""后台调度：5s 超时扫描（timeout_graph）+ 30s 迟到事件补偿（不实时推送）。"""

from __future__ import annotations

import logging
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import select

from app.config import get_settings
from app.db import SessionLocal
from app.graph.timeout import run_timeout_check
from app.models import Disposal, LateEvent
from app.services.bus import TOPIC_LATE_COMPENSATED, get_bus
from app.utils import iso_local, utc_now

logger = logging.getLogger(__name__)

_scheduler: BackgroundScheduler | None = None
STATE: dict[str, Any] = {"timeoutScans": 0, "escalations": 0, "lateCompensated": 0, "lastTimeoutScanAt": None}


def _now_naive():
    return utc_now().replace(tzinfo=None)


def scan_timeouts() -> int:
    """扫描 WAITING 超期且未升级的处置 → timeout_graph；返回本次升级数量。"""
    session = SessionLocal()
    escalated = 0
    try:
        now = _now_naive()
        rows = list(
            session.scalars(
                select(Disposal)
                .where(
                    Disposal.status == "WAITING",
                    Disposal.deadline.is_not(None),
                    Disposal.deadline <= now,
                    Disposal.escalated_at.is_(None),
                )
                .order_by(Disposal.deadline.asc())
                .limit(100)
            ).all()
        )
        for disposal in rows:
            event_id = disposal.event_id
            try:
                result = run_timeout_check(session, event_id)
                session.commit()
                if result.get("escalated"):
                    escalated += 1
            except Exception:  # noqa: BLE001 - 单条失败不影响后续
                session.rollback()
                logger.exception("超时升级失败 event=%s", event_id)
        STATE["timeoutScans"] += 1
        STATE["escalations"] += escalated
        STATE["lastTimeoutScanAt"] = iso_local(now)
        return escalated
    finally:
        session.close()


def compensate_late_events() -> int:
    """迟到事件补偿：后台标记已处理并更新处置（不实时推送）。"""
    session = SessionLocal()
    compensated = 0
    try:
        rows = list(
            session.scalars(
                select(LateEvent).where(LateEvent.processed.is_(False)).order_by(LateEvent.id.asc()).limit(100)
            ).all()
        )
        for late in rows:
            disposal = session.scalar(select(Disposal).where(Disposal.event_id == late.event_id))
            if disposal is not None and disposal.status == "LATE_PENDING":
                import json

                actions = disposal.actions
                actions.append(
                    {
                        "action": "late_compensation",
                        "detail": "后台补偿完成：迟到事件仅归档，不实时推送，不影响已发生的处置",
                    }
                )
                disposal.actions_json = json.dumps(actions, ensure_ascii=False)
                disposal.status = "SUPPRESSED"
                disposal.updated_at = _now_naive()
            late.processed = True
            late.note = f"{late.note}（后台补偿完成）"
            compensated += 1
        session.commit()
        STATE["lateCompensated"] += compensated
        if compensated:
            get_bus().publish(TOPIC_LATE_COMPENSATED, {"count": compensated})
        return compensated
    finally:
        session.close()


def run_tick() -> dict[str, int]:
    """测试/演示用：手动触发一轮扫描与补偿。"""
    return {"escalations": scan_timeouts(), "lateCompensated": compensate_late_events()}


def start_scheduler() -> BackgroundScheduler | None:
    global _scheduler
    settings = get_settings()
    if not settings.scheduler_enabled:
        return None
    if _scheduler is not None:
        return _scheduler
    scheduler = BackgroundScheduler(timezone="Asia/Shanghai")
    scheduler.add_job(
        scan_timeouts,
        "interval",
        seconds=settings.scheduler_interval_seconds,
        id="timeout_scan",
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        compensate_late_events,
        "interval",
        seconds=settings.late_compensation_interval_seconds,
        id="late_compensation",
        max_instances=1,
        coalesce=True,
    )
    scheduler.start()
    _scheduler = scheduler
    logger.info("后台调度已启动：timeout_scan=%ss, late_compensation=%ss", settings.scheduler_interval_seconds, settings.late_compensation_interval_seconds)
    return scheduler


def stop_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        try:
            _scheduler.shutdown(wait=False)
        except Exception:  # noqa: BLE001
            pass
        _scheduler = None


def scheduler_health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "enabled": bool(settings.scheduler_enabled),
        "running": bool(_scheduler is not None and _scheduler.running),
        "timeoutScanSeconds": settings.scheduler_interval_seconds,
        "lateCompensationSeconds": settings.late_compensation_interval_seconds,
        "stats": dict(STATE),
    }
