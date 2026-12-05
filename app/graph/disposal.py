"""处置 LangGraph（双图之一）：assess_risk → silent / advise_rest / escalate → await_reply → persist。

节点名固定（契约 §5，测试会断言）：
  assess_risk, silent, advise_rest, escalate, await_reply, persist
业务事实：判级在 rules_engine 完成，图只负责「按等级选分支 + 调工具 + 落处置记录」。
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.graph.state import DisposalState
from app.models import Disposal, Event
from app.risk.escalation import await_seconds, branch_for_risk, recent_advise_push, recent_escalation
from app.tools.registry import ToolError, call_tool
from app.utils import iso_local, utc_now

DISPOSAL_NODE_NAMES = ("assess_risk", "silent", "advise_rest", "escalate", "await_reply", "persist")


def _session(state: DisposalState):
    return state["db"]


def _now_naive():
    return utc_now().replace(tzinfo=None)


def _append_action(state: DisposalState, action: str, result: dict[str, Any] | None = None) -> None:
    item: dict[str, Any] = {"action": action}
    if result is not None:
        item["ok"] = bool(result.get("ok"))
        item["idempotentReuse"] = bool(result.get("idempotentReuse", False))
        if result.get("ok"):
            item["data"] = result.get("data", {})
        else:
            item["error"] = result.get("error", {})
    state.setdefault("actions", []).append(item)


def _safe_tool(
    state: DisposalState,
    name: str,
    params: dict[str, Any],
    branch: str,
) -> dict[str, Any] | None:
    session = _session(state)
    try:
        result = call_tool(
            session,
            name,
            params,
            branch=branch,
            event_id=state.get("event_id"),
            actor="disposal_graph",
        )
    except ToolError as exc:
        result = {"ok": False, "error": {"code": exc.code, "message": str(exc)}}
    _append_action(state, name, result)
    return result


def assess_risk(state: DisposalState) -> dict[str, Any]:
    """确认分支（判级已完成，这里只做映射）。"""
    branch = branch_for_risk(state.get("risk_level", "low"))
    return {"branch": branch, "status": "PENDING", "actions": [], "suppressed": False, "notify_count": 0}


def route_by_risk(state: DisposalState) -> str:
    return state.get("branch") or branch_for_risk(state.get("risk_level", "low"))


def silent(state: DisposalState) -> dict[str, Any]:
    state.setdefault("actions", []).append(
        {"action": "no_push", "detail": "低风险：仅记录，不打扰驾驶员"}
    )
    return {"status": "SILENT", "deadline": None, "deadline_utc": None}


def advise_rest(state: DisposalState) -> dict[str, Any]:
    session = _session(state)
    vin = state["vin"]
    risk_level = state.get("risk_level", "medium")
    previous = recent_advise_push(session, vin, risk_level, exclude_event_id=state.get("event_id"))
    if previous is not None:
        state.setdefault("actions", []).append(
            {
                "action": "cooldown_suppress",
                "detail": f"同车同风险 {5} 分钟内已提醒过（事件 {previous.event_id}），抑制重复推送",
            }
        )
        return {"status": "SUPPRESSED", "suppressed": True, "deadline": None, "deadline_utc": None}
    _safe_tool(state, "send_voice_alert", {"vin": vin, "level": "medium"}, "advise_rest")
    _safe_tool(state, "recommend_rest", {"vin": vin, "options": ["服务区休息", "咖啡因暂缓"]}, "advise_rest")
    deadline = _now_naive() + timedelta(seconds=await_seconds())
    return {
        "status": "WAITING",
        "deadline": iso_local(deadline),
        "deadline_utc": deadline,
        "suppressed": False,
    }


def escalate(state: DisposalState) -> dict[str, Any]:
    session = _session(state)
    vin = state["vin"]
    previous = recent_escalation(session, vin, exclude_event_id=state.get("event_id"))
    if previous is not None:
        state.setdefault("actions", []).append(
            {
                "action": "cooldown_suppress_escalation",
                "detail": f"同车 {5} 分钟内已升级过（事件 {previous.event_id}），本次不再重复升级",
            }
        )
        return {"status": "SUPPRESSED", "suppressed": True, "deadline": None, "deadline_utc": None}
    reasons = "；".join(state.get("reasons") or [])[:180] or "检测到高危疲劳"
    _safe_tool(state, "send_voice_alert", {"vin": vin, "level": "high"}, "escalate")
    _safe_tool(
        state,
        "notify_emergency_contact",
        {"vin": vin, "reason": reasons},
        "escalate",
    )
    now = _now_naive()
    deadline = now + timedelta(seconds=await_seconds())
    return {
        "status": "WAITING",
        "suppressed": False,
        "escalated": True,
        "escalated_at": now,
        "notify_count": 1,
        "deadline": iso_local(deadline),
        "deadline_utc": deadline,
    }


def await_reply(state: DisposalState) -> dict[str, Any]:
    """等待驾驶员回复；返回 WAITING + deadline 并结束（回复由 /events/{id}/reply 处理）。"""
    if state.get("status") == "SUPPRESSED":
        return {}
    deadline = state.get("deadline_utc") or (_now_naive() + timedelta(seconds=await_seconds()))
    return {"status": "WAITING", "deadline": iso_local(deadline), "deadline_utc": deadline}


def _load_disposal(session, event_id: str) -> Disposal | None:
    from sqlalchemy import select

    return session.scalar(select(Disposal).where(Disposal.event_id == event_id))


def persist(state: DisposalState) -> dict[str, Any]:
    """落 disposals 表；通过 save_disposal_record 工具记录动作清单（写审计）。"""
    session = _session(state)
    event_id = state["event_id"]
    disposal = _load_disposal(session, event_id)
    now = _now_naive()
    if disposal is None:
        disposal = Disposal(event_id=event_id, created_at=now)
        session.add(disposal)
        session.flush()
    disposal.branch = state.get("branch") or "silent"
    disposal.status = state.get("status") or "SILENT"
    disposal.actions_json = json.dumps(state.get("actions") or [], ensure_ascii=False, default=str)
    disposal.deadline = state.get("deadline_utc")
    disposal.escalated_at = state.get("escalated_at")
    disposal.notify_count = int(state.get("notify_count") or 0)
    disposal.suppressed = bool(state.get("suppressed", False))
    disposal.updated_at = now
    session.flush()
    # 走工具再写一次动作清单，保证「写工具 + 审计」链路被真实使用（幂等，不重复插入）
    try:
        call_tool(
            session,
            "save_disposal_record",
            {
                "event_id": event_id,
                "branch": disposal.branch,
                "actions": state.get("actions") or [],
                "outcome": disposal.status,
            },
            branch=disposal.branch,
            event_id=event_id,
            actor="disposal_graph",
        )
    except ToolError:
        pass
    session.flush()
    return {"status": disposal.status, "deadline": iso_local(disposal.deadline)}


def build_disposal_graph():
    builder = StateGraph(DisposalState)
    builder.add_node("assess_risk", assess_risk)
    builder.add_node("silent", silent)
    builder.add_node("advise_rest", advise_rest)
    builder.add_node("escalate", escalate)
    builder.add_node("await_reply", await_reply)
    builder.add_node("persist", persist)
    builder.add_edge(START, "assess_risk")
    builder.add_conditional_edges(
        "assess_risk",
        route_by_risk,
        {"silent": "silent", "advise_rest": "advise_rest", "escalate": "escalate"},
    )
    builder.add_edge("silent", "persist")
    builder.add_edge("advise_rest", "await_reply")
    builder.add_edge("escalate", "await_reply")
    builder.add_edge("await_reply", "persist")
    builder.add_edge("persist", END)
    return builder.compile()


disposal_graph = build_disposal_graph()


def run_disposal(session, event: Event, decision: Any) -> dict[str, Any]:
    """事件链路入口：把判级结果送进处置图，返回处置结果。"""
    state: DisposalState = {
        "db": session,
        "event": event,
        "event_id": event.event_id,
        "vin": event.vin,
        "trip_id": event.trip_id,
        "timestamp": event.ts,
        "risk_level": event.risk_level,
        "risk_score": event.risk_score,
        "reasons": event.reasons,
        "features": event.features,
        "context": event.context,
        "actions": [],
    }
    result = disposal_graph.invoke(state)
    return dict(result)
