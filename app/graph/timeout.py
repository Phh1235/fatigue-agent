"""超时升级 LangGraph（双图之二）：timeout_check → escalate → persist。

APScheduler 每 5s 扫描「WAITING 且已过 deadline 且 escalated_at 为空」的处置，
送入本图；escalate 节点有二次幂等保护（escalated_at 非空直接跳过），保证只升级一次。
"""

from __future__ import annotations

import json
from typing import Any

from langgraph.graph import END, START, StateGraph
from sqlalchemy import select

from app.graph.state import TimeoutState
from app.models import Disposal, Event
from app.tools.registry import ToolError, call_tool
from app.utils import iso_local, utc_now

TIMEOUT_NODE_NAMES = ("timeout_check", "escalate", "persist")


def _load(session, event_id: str) -> tuple[Disposal | None, Event | None]:
    disposal = session.scalar(select(Disposal).where(Disposal.event_id == event_id))
    event = session.scalar(select(Event).where(Event.event_id == event_id))
    return disposal, event


def _now_naive():
    return utc_now().replace(tzinfo=None)


def timeout_check(state: TimeoutState) -> dict[str, Any]:
    session = state["db"]
    disposal, _event = _load(session, state["event_id"])
    if disposal is None:
        return {"due": False}
    if disposal.status != "WAITING":
        return {"due": False, "disposal_id": disposal.id}
    if disposal.escalated_at is not None:
        return {"due": False, "disposal_id": disposal.id}
    if disposal.deadline is None or disposal.deadline > _now_naive():
        return {"due": False, "disposal_id": disposal.id}
    return {"due": True, "disposal_id": disposal.id, "actions": []}


def route_after_check(state: TimeoutState) -> str:
    return "escalate" if state.get("due") else "end"


def escalate(state: TimeoutState) -> dict[str, Any]:
    session = state["db"]
    disposal, event = _load(session, state["event_id"])
    if disposal is None or event is None:
        return {"escalated": False}
    if disposal.escalated_at is not None:
        return {"escalated": False}  # 二次扫描不重复升级
    actions: list[dict[str, Any]] = []
    for name, params in (
        ("send_voice_alert", {"vin": event.vin, "level": "high"}),
        (
            "notify_emergency_contact",
            {"vin": event.vin, "reason": "驾驶员在疲劳提醒后 30 秒内未回复，系统自动升级并通知联系人"},
        ),
    ):
        try:
            result = call_tool(
                session,
                name,
                params,
                branch="escalate",
                event_id=state["event_id"],
                actor="timeout_graph",
            )
        except ToolError as exc:
            result = {"ok": False, "error": {"code": exc.code, "message": str(exc)}}
        actions.append(
            {
                "action": name,
                "ok": bool(result.get("ok")),
                "idempotentReuse": bool(result.get("idempotentReuse", False)),
                "data": result.get("data", {}),
                "error": result.get("error", {}),
            }
        )
    now = _now_naive()
    disposal.escalated_at = now
    disposal.notify_count = int(disposal.notify_count or 0) + 1
    disposal.status = "ESCALATED"
    disposal.updated_at = now
    session.flush()
    return {"escalated": True, "actions": actions}


def persist(state: TimeoutState) -> dict[str, Any]:
    session = state["db"]
    disposal, _event = _load(session, state["event_id"])
    if disposal is None:
        return {}
    actions = disposal.actions
    known = {json.dumps(a, ensure_ascii=False, sort_keys=True) for a in actions}
    for action in state.get("actions") or []:
        key = json.dumps(action, ensure_ascii=False, sort_keys=True)
        if key not in known:
            actions.append(action)
            known.add(key)
    disposal.actions_json = json.dumps(actions, ensure_ascii=False, default=str)
    disposal.updated_at = _now_naive()
    session.flush()
    try:
        call_tool(
            session,
            "save_disposal_record",
            {
                "event_id": state["event_id"],
                "branch": "escalate",
                "outcome": disposal.status,
            },
            branch="escalate",
            event_id=state["event_id"],
            actor="timeout_graph",
        )
    except ToolError:
        pass
    session.flush()
    return {"escalated": bool(state.get("escalated"))}


def build_timeout_graph():
    builder = StateGraph(TimeoutState)
    builder.add_node("timeout_check", timeout_check)
    builder.add_node("escalate", escalate)
    builder.add_node("persist", persist)
    builder.add_edge(START, "timeout_check")
    builder.add_conditional_edges(
        "timeout_check",
        route_after_check,
        {"escalate": "escalate", "end": END},
    )
    builder.add_edge("escalate", "persist")
    builder.add_edge("persist", END)
    return builder.compile()


timeout_graph = build_timeout_graph()


def run_timeout_check(session, event_id: str) -> dict[str, Any]:
    result = timeout_graph.invoke({"db": session, "event_id": event_id})
    return dict(result)


def deadline_iso(disposal: Disposal | None) -> str | None:
    return iso_local(disposal.deadline) if disposal is not None else None
