"""行程报告：SQL 统计、模板叙事、数字校验拦截与 LLM 失败回退、幂等。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services import report_service
from app.services.report_service import (
    ReportNotFoundError,
    build_stats,
    template_narrative,
    validate_report_numbers,
)
from app.db import SessionLocal
from helpers import VIN, make_event


def _create_trip(client):
    high = client.post("/events", json=make_event("high")).json()
    trip_id = client.get(f"/events/{high['eventId']}").json()["tripId"]
    client.post("/events", json=make_event("medium", offset_seconds=60))
    client.post("/events", json=make_event("low", offset_seconds=120))
    return trip_id, high


def test_report_stats_from_sql_and_template_numbers(client):
    trip_id, high = _create_trip(client)
    created = client.post(f"/trips/{trip_id}/report", params={"use_llm": "false"})
    assert created.status_code == 200
    report = created.json()
    stats = report["stats"]
    assert stats["tripId"] == trip_id
    assert stats["vin"] == VIN
    assert stats["eventCount"] == 3
    assert stats["byRisk"] == {"high": 1, "medium": 1, "low": 1}
    assert stats["riskLevel"] == "high"
    assert stats["maxPerclos30s"] == pytest.approx(0.62)
    assert stats["maxClosedDurationMs"] == 4200
    assert stats["maxYawnCount60s"] == 1
    assert stats["avgSpeedKph"] == pytest.approx(100.0)
    assert stats["disposals"]["escalate"] == 1
    assert stats["disposals"]["advise_rest"] == 1
    assert stats["disposals"]["silent"] == 1
    assert stats["highRiskTimes"] and len(stats["highRiskTimes"]) == 1
    assert stats["topReasons"]
    assert report["narrative"]
    assert report["numberCheck"]["passed"] is True
    assert report["numberCheck"]["narrativeSource"] == "template"
    assert report["evidence"]["eventIds"]
    assert len(report["evidence"]["eventIds"]) == 3
    assert "SQL" in report["evidence"]["source"]


def test_template_narrative_passes_its_own_number_check(client):
    trip_id, _ = _create_trip(client)
    with SessionLocal() as session:
        stats = build_stats(session, trip_id)
    assert stats is not None
    narrative = template_narrative(stats)
    check = validate_report_numbers(narrative, stats)
    assert check["passed"] is True, check["violations"]
    assert check["checkedNumbers"] > 5


def test_validate_report_numbers_intercepts_fabricated_numbers(client):
    trip_id, _ = _create_trip(client)
    with SessionLocal() as session:
        stats = build_stats(session, trip_id)
    fabricated = "本行程共 999 起高危事件，最大 PERCLOS 为 0.88，最长闭眼 123456 毫秒。"
    check = validate_report_numbers(fabricated, stats)
    assert check["passed"] is False
    tokens = {item["token"] for item in check["violations"]}
    assert {"999", "0.88", "123456"} & tokens

    mixed = f"本行程共 {stats['eventCount']} 起事件，最高 PERCLOS {stats['maxPerclos30s']}，999 次误报。"
    assert validate_report_numbers(mixed, stats)["passed"] is False


def test_validate_report_numbers_tolerates_format_variants(client):
    trip_id, _ = _create_trip(client)
    with SessionLocal() as session:
        stats = build_stats(session, trip_id)
    variants = [
        f"共 {stats['eventCount']} 起疲劳事件。",
        f"共 {stats['eventCount']}.0 起疲劳事件。",
        f"平均车速约 {stats['avgSpeedKph']} 公里/小时。",
        f"最长连续闭眼 {stats['maxClosedDurationMs']} 毫秒。",
        f"事件发生在 {stats['firstEventAt']} 至 {stats['lastEventAt']}。",
    ]
    for text in variants:
        assert validate_report_numbers(text, stats)["passed"] is True, text


def test_llm_narrative_rejected_then_falls_back_to_template(client, monkeypatch):
    trip_id, _ = _create_trip(client)
    calls = {"n": 0}

    def fake_llm(messages, **kwargs):
        calls["n"] += 1
        return {"content": "LLM 写了一段包含 777 次事件和 0.99 的编造数字，但格式很流畅。"}

    monkeypatch.setattr(report_service, "llm_complete", fake_llm)
    monkeypatch.setattr(report_service, "get_settings", lambda: SimpleNamespace(llm_active=True))
    response = client.post(f"/trips/{trip_id}/report", params={"use_llm": "true"})
    assert response.status_code == 200
    report = response.json()
    check = report["numberCheck"]
    assert check["fallback"] is True
    assert check["narrativeSource"] == "template"
    assert check["rewrites"] == 3  # 首次 + 2 次重写
    assert calls["n"] == 3
    assert check["passed"] is True
    assert "777" not in report["narrative"]


def test_llm_narrative_accepted_when_numbers_match(client, monkeypatch):
    trip_id, _ = _create_trip(client)
    with SessionLocal() as session:
        stats = build_stats(session, trip_id)

    def fake_llm(messages, **kwargs):
        return {"content": template_narrative(stats)}

    monkeypatch.setattr(report_service, "llm_complete", fake_llm)
    monkeypatch.setattr(report_service, "get_settings", lambda: SimpleNamespace(llm_active=True))
    report = client.post(f"/trips/{trip_id}/report", params={"use_llm": "true"}).json()
    check = report["numberCheck"]
    assert check["passed"] is True
    assert check["narrativeSource"] == "llm"
    assert check["rewrites"] == 0
    assert check["fallback"] is False


def test_llm_exception_falls_back_to_template(client, monkeypatch):
    trip_id, _ = _create_trip(client)
    calls = {"n": 0}

    def broken_llm(messages, **kwargs):
        calls["n"] += 1
        raise RuntimeError("网络不可用")

    monkeypatch.setattr(report_service, "llm_complete", broken_llm)
    monkeypatch.setattr(report_service, "get_settings", lambda: SimpleNamespace(llm_active=True))
    report = client.post(f"/trips/{trip_id}/report", params={"use_llm": "true"}).json()
    assert report["numberCheck"]["fallback"] is True
    assert report["numberCheck"]["passed"] is True
    assert calls["n"] == 1


def test_report_is_idempotent_upsert(client):
    trip_id, _ = _create_trip(client)
    first = client.post(f"/trips/{trip_id}/report", params={"use_llm": "false"}).json()
    second = client.post(f"/trips/{trip_id}/report", params={"use_llm": "false"}).json()
    assert first["reportId"] == second["reportId"] == f"RPT_{trip_id}"
    with SessionLocal() as session:
        from app.models import TripReport

        assert session.query(TripReport).count() == 1


def test_get_report_before_generate_returns_404(client):
    response = client.get("/trips/T-NOT-EXIST/report")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"

    with pytest.raises(ReportNotFoundError):
        with SessionLocal() as session:
            report_service.get_report(session, "T-NOT-EXIST")
