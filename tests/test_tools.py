"""工具注册表/权限/幂等/审计。"""

from __future__ import annotations

import pytest

from app.db import SessionLocal
from app.models import Disposal, ToolAudit, TripReport
from app.tools.registry import (
    ToolNotFound,
    ToolValidationError,
    call_tool,
    get_manifest,
    get_tool,
    list_tools,
    params_digest,
    tool_audit_count,
)
from helpers import VIN, make_event

EXPECTED_TOOLS = {
    "query_trip_context",
    "query_nearby_service_area",
    "query_driver_history",
    "send_voice_alert",
    "recommend_rest",
    "notify_emergency_contact",
    "save_disposal_record",
    "generate_trip_report",
}


def _session():
    return SessionLocal()


def test_manifest_and_registry_are_consistent():
    manifest = get_manifest()
    tools = list_tools()
    assert len(tools) == 8
    assert {tool["name"] for tool in tools} == EXPECTED_TOOLS
    assert {item["name"] for item in manifest["tools"]} == EXPECTED_TOOLS
    for tool in tools:
        assert tool["description"] and tool["usage"] and tool["notUsage"]
        assert tool["paramsSchema"]["type"] == "object"
        assert isinstance(tool["readOnly"], bool)
        assert tool["allowedBranches"]
    assert get_tool("send_voice_alert")["name"] == "send_voice_alert"


def test_unknown_tool_raises_and_returns_error():
    with pytest.raises(ToolNotFound):
        get_tool("no_such_tool")
    with _session() as session:
        with pytest.raises(ToolNotFound):
            call_tool(session, "no_such_tool", {}, branch=None, actor="test")


def test_readonly_tool_reads_events_and_audits(client):
    event = client.post("/events", json=make_event("high")).json()
    with _session() as session:
        result = call_tool(session, "query_trip_context", {"vin": VIN}, branch=None, actor="test")
        assert result["ok"] is True
        data = result["data"]
        assert data["eventCount"] >= 1
        assert data["byRisk"]["high"] >= 1
        assert data["latestEvent"]["eventId"] == event["eventId"]
        before = tool_audit_count(session, "query_trip_context")
        assert before == 1
        assert result["auditId"]
        # 只读工具重复调用不缓存（每次真实查询并留审计）
        call_tool(session, "query_trip_context", {"vin": VIN}, branch=None, actor="test")
        assert tool_audit_count(session, "query_trip_context") == 2


def test_nearby_service_area_with_facilities_filter(client):
    with _session() as session:
        result = call_tool(
            session,
            "query_nearby_service_area",
            {"vin": VIN, "radius_km": 100, "facilities": ["加油"]},
            branch=None,
            actor="test",
        )
        assert result["ok"] is True
        data = result["data"]
        assert data["count"] >= 1
        assert data["datasetNote"]
        assert len(data["areas"]) <= 3
        for area in data["areas"]:
            assert "加油" in area["facilities"]
        narrowed = call_tool(
            session,
            "query_nearby_service_area",
            {"vin": VIN, "radius_km": 3},
            branch=None,
            actor="test",
        )
        assert narrowed["data"]["count"] == 0


def test_query_driver_history_without_mapping_is_honest(client):
    with _session() as session:
        result = call_tool(session, "query_driver_history", {"driver_id": "D-UNKNOWN"}, branch=None, actor="test")
        assert result["ok"] is True
        assert "note" in result["data"]


def test_voice_and_rest_tools_respect_branch(client):
    with _session() as session:
        voice = call_tool(
            session, "send_voice_alert", {"vin": VIN, "level": "high"}, branch="escalate", actor="test"
        )
        assert voice["ok"] is True
        assert voice["data"]["level"] == "high"
        assert voice["data"]["delivered"] is True
        rest = call_tool(
            session, "recommend_rest", {"vin": VIN, "options": ["服务区休息"]}, branch="advise_rest", actor="test"
        )
        assert rest["ok"] is True
        assert rest["data"]["plan"]
        from app.tools.registry import ToolForbidden

        with pytest.raises(ToolForbidden):
            call_tool(
                session,
                "notify_emergency_contact",
                {"vin": VIN, "reason": "测试"},
                branch="advise_rest",
                actor="test",
            )


def test_notify_emergency_contact_is_idempotent_per_event(client):
    with _session() as session:
        first = call_tool(
            session,
            "notify_emergency_contact",
            {"vin": VIN, "reason": "疲劳未回复"},
            branch="escalate",
            event_id="EV-IDEMPOTENT-NOTIFY",
            actor="test",
        )
        second = call_tool(
            session,
            "notify_emergency_contact",
            {"vin": VIN, "reason": "疲劳未回复"},
            branch="escalate",
            event_id="EV-IDEMPOTENT-NOTIFY",
            actor="test",
        )
        assert first["ok"] is True
        assert second["ok"] is True
        assert second["idempotentReuse"] is True
        assert tool_audit_count(session, "notify_emergency_contact") == 1


def test_save_disposal_record_merge_and_idempotency(client):
    event_id = client.post("/events", json=make_event("high")).json()["eventId"]
    params = {
        "event_id": event_id,
        "branch": "escalate",
        "actions": [{"action": "extra_test_action"}],
        "outcome": "CLOSED",
    }
    with _session() as session:
        first = call_tool(session, "save_disposal_record", params, branch="escalate", event_id=event_id, actor="test")
        assert first["ok"] is True
        disposal = session.query(Disposal).filter(Disposal.event_id == event_id).one()
        assert disposal.status == "CLOSED"
        assert "extra_test_action" in disposal.actions_json
        count_actions = len(disposal.actions)
        second = call_tool(session, "save_disposal_record", params, branch="escalate", event_id=event_id, actor="test")
        assert second["idempotentReuse"] is True
        session.refresh(disposal)
        assert len(disposal.actions) == count_actions


def test_generate_trip_report_tool_is_idempotent(client):
    event = client.post("/events", json=make_event("high")).json()
    trip_id = client.get(f"/events/{event['eventId']}").json()["tripId"]
    with _session() as session:
        first = call_tool(session, "generate_trip_report", {"trip_id": trip_id}, branch=None, actor="test")
        assert first["ok"] is True
        assert first["data"]["tripId"] == trip_id
        second = call_tool(session, "generate_trip_report", {"trip_id": trip_id}, branch=None, actor="test")
        assert second["ok"] is True
        assert second["idempotentReuse"] is True
        assert session.query(TripReport).count() == 1


def test_validation_error_is_raised_before_execution():
    with _session() as session:
        # 缺少必填参数
        with pytest.raises(ToolValidationError):
            call_tool(session, "send_voice_alert", {}, branch=None, actor="test")
        # 数值越界
        with pytest.raises(ToolValidationError):
            call_tool(session, "query_driver_history", {"days": 0}, branch=None, actor="test")
        with pytest.raises(ToolValidationError):
            call_tool(session, "query_trip_context", {"vin": VIN, "unknown_field": 1}, branch=None, actor="test")


def test_params_digest_is_order_insensitive():
    a = params_digest("query_trip_context", {"vin": VIN, "at": "2026-12-05T10:00:00+08:00"}, None)
    b = params_digest("query_trip_context", {"at": "2026-12-05T10:00:00+08:00", "vin": VIN}, None)
    assert a == b and len(a) == 64


def test_tool_audit_count_by_name(client):
    client.post("/events", json=make_event("low"))
    with _session() as session:
        assert tool_audit_count(session, "save_disposal_record") == 1
        total = session.query(ToolAudit).count()
        assert total >= 1
        assert tool_audit_count(session) == total
