"""HTTP API 路由（契约 §6）。"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Body, Depends, Query
from fastapi.responses import HTMLResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.schemas import ChatIn, ChatOut, EventAcceptedOut, EventIn, ReplyIn, ReplyOut, ToolCallIn
from app.services import event_service, report_service
from app.services.bus import get_bus
from app.services.chat_service import chat as chat_service_chat
from app.services.scheduler import scheduler_health
from app.tools.registry import call_tool, list_tools, tool_audit_count
from app.vision.extractor import replay_scenario

router = APIRouter()


@router.get("/", tags=["meta"])
def index() -> dict[str, Any]:
    settings = get_settings()
    return {
        "name": settings.app_name,
        "version": settings.version,
        "demo": "/demo",
        "health": "/health",
        "apiDoc": "/docs",
    }


@router.get("/health", tags=["meta"])
def health(db: Session = Depends(get_db)) -> dict[str, Any]:
    settings = get_settings()
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001 - 健康检查不抛出
        db_ok = False
    tools_count = len(list_tools())
    late_pending = 0
    try:
        from app.models import LateEvent

        late_pending = int(db.query(LateEvent).filter(LateEvent.processed.is_(False)).count())
    except Exception:  # noqa: BLE001
        late_pending = -1
    return {
        "status": "ok" if db_ok else "degraded",
        "db": "ok" if db_ok else "error",
        "llm": settings.llm_mode,
        "version": settings.version,
        "eventBus": settings.event_bus,
        "scheduler": scheduler_health(),
        "tools": tools_count,
        "latePending": late_pending,
    }


# ------------------------------------------------------------------ events
@router.post("/events", response_model=EventAcceptedOut, tags=["events"])
def create_event(payload: EventIn, db: Session = Depends(get_db)) -> dict[str, Any]:
    """上报一条疲劳事件：严格校验 → 幂等 → 判级 → 落库 → 触发处置。"""
    return event_service.process_event(db, payload)


@router.get("/events", tags=["events"])
def list_events(
    vin: str | None = Query(default=None, min_length=1, max_length=32),
    trip_id: str | None = Query(default=None, min_length=1, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    events = event_service.get_events(db, vin=vin, trip_id=trip_id, limit=limit)
    return {"count": len(events), "events": events}


@router.get("/events/{event_id}", tags=["events"])
def get_event(event_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return event_service.get_event(db, event_id)


@router.post("/events/{event_id}/reply", response_model=ReplyOut, tags=["events"])
def reply_event(event_id: str, payload: ReplyIn, db: Session = Depends(get_db)) -> dict[str, Any]:
    """司机反馈：resting 结束处置；continue 保持等待直到超时升级。"""
    return event_service.reply_event(db, event_id, payload.reply)


@router.get("/trips/{trip_id}/events", tags=["trips"])
def trip_events(trip_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return event_service.get_trip_events(db, trip_id)


# ------------------------------------------------------------------ report
@router.post("/trips/{trip_id}/report", tags=["trips"])
def create_trip_report(
    trip_id: str,
    use_llm: bool | None = Query(default=None, description="仅测试用；默认按 LLM_ENABLED 配置"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    report = report_service.generate_report(db, trip_id, use_llm=use_llm)
    if report is None:
        from app.services.report_service import ReportNotFoundError

        raise ReportNotFoundError(f"行程不存在或没有事件：{trip_id}")
    return report


@router.get("/trips/{trip_id}/report", tags=["trips"])
def get_trip_report(trip_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return report_service.get_report(db, trip_id)


# ---------------------------------------------------------------- features
@router.get("/features/replay", tags=["features"])
def features_replay(
    scenario: Literal["normal", "blink", "yawn", "head_down"] = Query(default="normal"),
    limit: int = Query(default=300, ge=1, le=1000),
    calibrate: bool = Query(default=True),
) -> dict[str, Any]:
    return replay_scenario(scenario, limit=limit, calibrate=calibrate)


# -------------------------------------------------------------------- chat
@router.post("/chat", response_model=ChatOut, tags=["chat"])
def chat(payload: ChatIn, db: Session = Depends(get_db)) -> dict[str, Any]:
    return chat_service_chat(
        db,
        payload.message,
        vin=payload.vin,
        trip_id=payload.tripId,
        session_id=payload.sessionId,
    )


# ------------------------------------------------------------------- tools
@router.get("/tools", tags=["tools"])
def tools() -> dict[str, Any]:
    items = list_tools()
    return {"count": len(items), "tools": items}


@router.post("/tools/{tool_name}/invoke", tags=["tools"])
def invoke_tool(
    tool_name: str,
    payload: ToolCallIn = Body(default_factory=ToolCallIn),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """直接调用工具（演示/联调用；业务主链路仍由状态机驱动）。"""
    if payload.name and payload.name != tool_name:
        from app.tools.registry import ToolValidationError

        raise ToolValidationError(f"请求体工具名 {payload.name} 与路径 {tool_name} 不一致")
    params = dict(payload.params or {})
    if payload.vin and "vin" not in params:
        params.setdefault("vin", payload.vin)
    return call_tool(
        db,
        tool_name,
        params,
        branch=payload.branch,
        event_id=payload.eventId,
        actor="api",
    )


@router.get("/tools/audit/count", tags=["tools"])
def tools_audit_count(
    tool_name: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return {"tool": tool_name, "count": tool_audit_count(db, tool_name)}


# ------------------------------------------------------------- evaluation
@router.get("/evaluation/summary", tags=["meta"])
def evaluation_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    from app.models import Disposal, Event, LateEvent, ToolAudit
    from app.tools.llm_router import get_llm_stats

    events = db.query(Event).all()
    by_risk = {"high": 0, "medium": 0, "low": 0}
    for event in events:
        by_risk[event.risk_level] = by_risk.get(event.risk_level, 0) + 1
    disposals = db.query(Disposal).all()
    by_branch = {"silent": 0, "advise_rest": 0, "escalate": 0}
    for disposal in disposals:
        by_branch[disposal.branch] = by_branch.get(disposal.branch, 0) + 1
    tool_counts: dict[str, int] = {}
    for audit in db.query(ToolAudit).all():
        tool_counts[audit.tool_name] = tool_counts.get(audit.tool_name, 0) + 1
    return {
        "events": len(events),
        "byRisk": by_risk,
        "disposals": len(disposals),
        "byBranch": by_branch,
        "lateEvents": int(db.query(LateEvent).count()),
        "latePending": int(db.query(LateEvent).filter(LateEvent.processed.is_(False)).count()),
        "toolCalls": sum(tool_counts.values()),
        "toolCounts": tool_counts,
        "llm": get_llm_stats(),
        "scheduler": scheduler_health(),
        "bus": get_bus().health(),
        "knowledge": _knowledge_count(),
    }


def _knowledge_count() -> int:
    try:
        from app.services.rag import get_knowledge_base

        return len(get_knowledge_base().docs)
    except Exception:  # noqa: BLE001
        return -1


# -------------------------------------------------------------------- demo
@router.get("/demo", response_class=HTMLResponse, tags=["meta"])
def demo() -> str:
    from app.demo_html import build_demo_html

    return build_demo_html()
