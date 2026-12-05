"""处置链路：双图节点名、三分支、回复、超时只升级一次、冷却抑制、工具越权。"""

from __future__ import annotations

import pytest

from app.db import SessionLocal
from app.graph.disposal import DISPOSAL_NODE_NAMES, disposal_graph
from app.graph.timeout import TIMEOUT_NODE_NAMES, timeout_graph
from app.models import Disposal, Event, ToolAudit
from app.services import scheduler
from app.tools.registry import ToolForbidden, check_branch, tool_audit_count
from app.utils import utc_now
from helpers import VIN, make_event


def _set_deadline_past(event_id: str, seconds: int = 5) -> None:
    from datetime import timedelta

    with SessionLocal() as session:
        disposal = session.query(Disposal).filter(Disposal.event_id == event_id).one()
        disposal.deadline = utc_now().replace(tzinfo=None) - timedelta(seconds=seconds)
        session.commit()


def _tool_count(tool_name: str) -> int:
    with SessionLocal() as session:
        return tool_audit_count(session, tool_name)


def test_graph_node_names_are_fixed_by_contract():
    assert DISPOSAL_NODE_NAMES == ("assess_risk", "silent", "advise_rest", "escalate", "await_reply", "persist")
    assert TIMEOUT_NODE_NAMES == ("timeout_check", "escalate", "persist")
    disposal_nodes = set(disposal_graph.get_graph().nodes)
    for name in DISPOSAL_NODE_NAMES:
        assert name in disposal_nodes
    timeout_nodes = set(timeout_graph.get_graph().nodes)
    for name in TIMEOUT_NODE_NAMES:
        assert name in timeout_nodes


def test_three_branches_write_disposals(client):
    high = client.post("/events", json=make_event("high")).json()
    medium = client.post("/events", json=make_event("medium", offset_seconds=30)).json()
    low = client.post("/events", json=make_event("low", offset_seconds=60)).json()
    with SessionLocal() as session:
        assert session.query(Disposal).filter(Disposal.event_id == high["eventId"]).one().branch == "escalate"
        assert session.query(Disposal).filter(Disposal.event_id == medium["eventId"]).one().branch == "advise_rest"
        assert session.query(Disposal).filter(Disposal.event_id == low["eventId"]).one().branch == "silent"
        # 低风险不打扰：不调用语音告警
        low_actions = session.query(Disposal).filter(Disposal.event_id == low["eventId"]).one().actions_json
    assert "send_voice_alert" not in low_actions
    assert _tool_count("send_voice_alert") == 2  # high + medium 各一次
    assert _tool_count("notify_emergency_contact") == 1


def test_high_escalation_is_not_repeated_by_timeout_scan(client):
    body = client.post("/events", json=make_event("high")).json()
    escalations = scheduler.scan_timeouts()
    assert escalations == 0
    with SessionLocal() as session:
        disposal = session.query(Disposal).filter(Disposal.event_id == body["eventId"]).one()
        assert disposal.status == "WAITING"
        assert disposal.notify_count == 1
    assert _tool_count("notify_emergency_contact") == 1


def test_timeout_escalates_medium_event_exactly_once(client):
    body = client.post("/events", json=make_event("medium")).json()
    event_id = body["eventId"]
    _set_deadline_past(event_id)

    assert scheduler.scan_timeouts() == 1
    with SessionLocal() as session:
        disposal = session.query(Disposal).filter(Disposal.event_id == event_id).one()
        assert disposal.status == "ESCALATED"
        assert disposal.notify_count == 1
        assert disposal.escalated_at is not None
        assert "notify_emergency_contact" in disposal.actions_json
        assert "send_voice_alert" in disposal.actions_json
    assert _tool_count("notify_emergency_contact") == 1

    # 二次扫描不重复升级
    assert scheduler.scan_timeouts() == 0
    assert _tool_count("notify_emergency_contact") == 1


def test_driver_continue_then_timeout_escalates_once(client):
    event_id = client.post("/events", json=make_event("medium")).json()["eventId"]
    client.post(f"/events/{event_id}/reply", json={"reply": "continue"})
    _set_deadline_past(event_id)
    assert scheduler.scan_timeouts() == 1
    assert scheduler.scan_timeouts() == 0
    assert _tool_count("notify_emergency_contact") == 1


def test_cooldown_suppresses_repeat_push_but_keeps_event(client):
    first = client.post("/events", json=make_event("high")).json()
    second = client.post("/events", json=make_event("high", offset_seconds=120)).json()
    assert second["eventId"] != first["eventId"]
    assert second["disposition"]["suppressed"] is True
    assert second["disposition"]["status"] == "SUPPRESSED"
    assert second["disposition"]["notifyCount"] == 0
    with SessionLocal() as session:
        assert session.query(Event).count() == 2  # 事件仍落库
        assert session.query(Disposal).count() == 2
    assert _tool_count("notify_emergency_contact") == 1


def test_cooldown_suppresses_medium_repeat(client):
    client.post("/events", json=make_event("medium"))
    second = client.post("/events", json=make_event("medium", offset_seconds=60)).json()
    assert second["disposition"]["suppressed"] is True
    assert second["disposition"]["status"] == "SUPPRESSED"
    assert _tool_count("recommend_rest") == 1


def test_tool_branch_permissions():
    with pytest.raises(ToolForbidden):
        check_branch("notify_emergency_contact", "advise_rest")
    with pytest.raises(ToolForbidden):
        check_branch("recommend_rest", "escalate")
    with pytest.raises(ToolForbidden):
        check_branch("send_voice_alert", "silent")
    check_branch("notify_emergency_contact", "escalate")
    check_branch("recommend_rest", "advise_rest")
    check_branch("send_voice_alert", "escalate")
    check_branch("query_trip_context", "silent")


def test_tool_forbidden_via_api(client):
    response = client.post(
        "/tools/recommend_rest/invoke",
        json={"name": "recommend_rest", "params": {"vin": VIN}, "branch": "escalate"},
    )
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "TOOL_FORBIDDEN"


def test_tool_audit_persisted_for_disposal_chain(client):
    client.post("/events", json=make_event("high"))
    with SessionLocal() as session:
        audits = session.query(ToolAudit).all()
        names = [audit.tool_name for audit in audits]
        assert "send_voice_alert" in names
        assert "notify_emergency_contact" in names
        assert "save_disposal_record" in names
        for audit in audits:
            assert audit.result_ok is True
            assert audit.params_digest
