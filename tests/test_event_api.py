"""事件 API：严格校验 422、幂等、迟到、列表/详情、回复、报告与评测汇总。"""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.db import SessionLocal
from app.models import Disposal, Event, LateEvent
from app.services import scheduler
from app.utils import iso_local, utc_now
from helpers import VIN, VIN2, make_event


def test_health_and_tools(client):
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["db"] == "ok"
    assert body["tools"] == 8
    assert body["eventBus"] == "memory"
    assert "scheduler" in body

    tools = client.get("/tools")
    assert tools.status_code == 200
    data = tools.json()
    assert data["count"] == 8
    names = {item["name"] for item in data["tools"]}
    assert "notify_emergency_contact" in names
    for item in data["tools"]:
        assert item["description"] and item["usage"] and item["notUsage"]
        assert item["paramsSchema"]["type"] == "object"


def test_index_and_unknown_route(client):
    assert client.get("/").json()["demo"] == "/demo"
    missing = client.get("/no-such-route")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "NOT_FOUND"


def test_high_event_escalates_immediately(client):
    response = client.post("/events", json=make_event("high"))
    assert response.status_code == 200
    body = response.json()
    assert body["riskLevel"] == "high"
    assert body["duplicate"] is False
    assert body["late"] is False
    assert body["reasons"]
    disposition = body["disposition"]
    assert disposition["branch"] == "escalate"
    assert disposition["status"] == "WAITING"
    assert disposition["notifyCount"] == 1
    assert disposition["escalatedAt"]
    assert disposition["deadline"]
    assert disposition["alerted"] is True


def test_medium_and_low_branches(client):
    medium = client.post("/events", json=make_event("medium")).json()
    assert medium["riskLevel"] == "medium"
    assert medium["disposition"]["branch"] == "advise_rest"
    assert medium["disposition"]["status"] == "WAITING"
    assert medium["disposition"]["notifyCount"] == 0

    low = client.post("/events", json=make_event("low", offset_seconds=10)).json()
    assert low["riskLevel"] == "low"
    assert low["disposition"]["branch"] == "silent"
    assert low["disposition"]["status"] == "SILENT"
    assert low["disposition"]["deadline"] is None


def test_duplicate_event_returns_first_result_and_is_idempotent(client):
    payload = make_event("high")
    first = client.post("/events", json=payload).json()
    second = client.post("/events", json=payload)
    assert second.status_code == 200
    duplicate = second.json()
    assert duplicate["duplicate"] is True
    assert duplicate["eventId"] == first["eventId"]
    assert duplicate["riskLevel"] == first["riskLevel"]
    assert duplicate["disposition"]["branch"] == first["disposition"]["branch"]
    with SessionLocal() as session:
        assert session.query(Event).count() == 1
        assert session.query(Disposal).count() == 1


def test_duplicate_vin_timestamp_different_event_id_is_still_idempotent(client):
    payload = make_event("medium")
    first = client.post("/events", json=payload).json()
    other = dict(payload)
    other["eventId"] = "EV-DIFFERENT-ID-0001"
    second = client.post("/events", json=other)
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["eventId"] == first["eventId"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload["features"].pop("perclos30s"),
        lambda payload: payload["features"].update({"extra": 1}),
        lambda payload: payload.update({"vin": "TOO-SHORT"}),
        lambda payload: payload.update({"timestamp": "2026-12-05T10:00:00"}),
        lambda payload: payload["context"].update({"speedKph": 300}),
        lambda payload: payload["features"].update({"ear": 1.5}),
    ],
)
def test_validation_errors_return_422(client, mutate):
    payload = make_event("low")
    mutate(payload)
    response = client.post("/events", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["details"]


def test_late_event_is_persisted_and_compensated(client):
    payload = make_event("high", offset_seconds=-120)
    response = client.post("/events", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["late"] is True
    assert body["disposition"]["status"] == "LATE_PENDING"
    assert body["disposition"]["suppressed"] is True

    with SessionLocal() as session:
        late = session.query(LateEvent).one()
        assert late.processed is False
        event_id = late.event_id
        assert session.query(Event).count() == 1

    compensated = scheduler.compensate_late_events()
    assert compensated == 1
    with SessionLocal() as session:
        assert session.query(LateEvent).one().processed is True
        disposal = session.query(Disposal).filter(Disposal.event_id == event_id).one()
        assert disposal.status == "SUPPRESSED"
        assert "late_compensation" in disposal.actions_json
    assert scheduler.compensate_late_events() == 0


def test_reply_resting_closes_waiting_disposal(client):
    body = client.post("/events", json=make_event("medium")).json()
    event_id = body["eventId"]
    reply = client.post(f"/events/{event_id}/reply", json={"reply": "resting"})
    assert reply.status_code == 200
    data = reply.json()
    assert data["status"] == "CLOSED"
    assert data["deadline"] is None

    detail = client.get(f"/events/{event_id}")
    assert detail.status_code == 200
    assert detail.json()["disposition"]["status"] == "CLOSED"


def test_reply_continue_keeps_waiting(client):
    event_id = client.post("/events", json=make_event("high")).json()["eventId"]
    reply = client.post(f"/events/{event_id}/reply", json={"reply": "continue"}).json()
    assert reply["status"] == "WAITING"
    assert reply["deadline"]


def test_reply_errors(client):
    low = client.post("/events", json=make_event("low")).json()["eventId"]
    conflict = client.post(f"/events/{low}/reply", json={"reply": "resting"})
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "CONFLICT"

    missing = client.post("/events/EV-NOT-EXIST/reply", json={"reply": "resting"})
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "NOT_FOUND"

    invalid = client.post(f"/events/{low}/reply", json={"reply": "sleeping"})
    assert invalid.status_code == 422


def test_list_events_and_trip_detail(client):
    first = client.post("/events", json=make_event("high")).json()
    client.post("/events", json=make_event("low", vin=VIN2, offset_seconds=30))
    listing = client.get("/events", params={"vin": VIN}).json()
    assert listing["count"] == 1
    assert listing["events"][0]["eventId"] == first["eventId"]

    detail = client.get(f"/events/{first['eventId']}").json()
    trip_id = detail["tripId"]
    assert trip_id.startswith("T")
    trip = client.get(f"/trips/{trip_id}/events").json()
    assert trip["tripId"] == trip_id
    assert trip["count"] == 1

    assert client.get("/events/EV-MISSING-0001").status_code == 404


def test_trip_report_generate_and_get(client):
    event = client.post("/events", json=make_event("high")).json()
    trip_id = client.get(f"/events/{event['eventId']}").json()["tripId"]
    created = client.post(f"/trips/{trip_id}/report", params={"use_llm": "false"})
    assert created.status_code == 200
    report = created.json()
    assert report["tripId"] == trip_id
    assert report["stats"]["eventCount"] == 1
    assert report["stats"]["byRisk"]["high"] == 1
    assert report["numberCheck"]["passed"] is True
    assert report["evidence"]["eventIds"] == [event["eventId"]]

    again = client.post(f"/trips/{trip_id}/report", params={"use_llm": "false"}).json()
    assert again["reportId"] == report["reportId"]
    fetched = client.get(f"/trips/{trip_id}/report")
    assert fetched.status_code == 200
    assert fetched.json()["narrative"] == again["narrative"]

    missing = client.get("/trips/T-NOT-EXIST/report")
    assert missing.status_code == 404


def test_evaluation_summary_and_demo(client):
    client.post("/events", json=make_event("high"))
    summary = client.get("/evaluation/summary").json()
    assert summary["events"] == 1
    assert summary["byRisk"]["high"] == 1
    assert summary["byBranch"]["escalate"] == 1
    assert summary["knowledge"] >= 30

    demo = client.get("/demo")
    assert demo.status_code == 200
    assert "text/html" in demo.headers["content-type"]
    assert "/events" in demo.text and "/chat" in demo.text


def test_event_bus_history_records_processed_events(client):
    from app.services.bus import TOPIC_EVENT_PROCESSED, get_bus

    client.post("/events", json=make_event("medium"))
    history = get_bus().history()
    assert any(item["topic"] == TOPIC_EVENT_PROCESSED for item in history)


def test_deadline_is_about_30_seconds_in_future(client):
    body = client.post("/events", json=make_event("medium")).json()
    deadline = body["disposition"]["deadline"]
    from datetime import datetime

    parsed = datetime.fromisoformat(deadline)
    now = utc_now().astimezone(parsed.tzinfo)
    delta = (parsed - now).total_seconds()
    assert 25 <= delta <= 35
