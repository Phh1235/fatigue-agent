"""杂项 API：健康检查、特征回放、工具清单、评测汇总、演示页、错误体契约。"""

from __future__ import annotations

import pytest

from helpers import VIN, make_event

SCENARIOS = ("normal", "blink", "yawn", "head_down")


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["db"] == "ok"
    assert body["llm"] in {"offline", "deepseek"}
    assert body["version"]
    assert body["eventBus"] == "memory"
    assert body["tools"] == 8
    assert "scheduler" in body


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert "驾驶疲劳风险处置 Agent" in body["name"]
    assert "/demo" in body["demo"]
    assert "/docs" in body["apiDoc"]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_features_replay_all_scenarios(client, scenario):
    response = client.get(f"/features/replay?scenario={scenario}&limit=300")
    assert response.status_code == 200
    body = response.json()
    assert body["scenario"] == scenario
    assert len(body["frames"]) == 300
    assert body["summary"]["faces"] == 300
    frame = body["frames"][0]
    for field in (
        "timestampMs",
        "ear",
        "earLeft",
        "earRight",
        "mar",
        "perclos30s",
        "perclos60s",
        "closedDurationMs",
        "yawnCount60s",
        "earThreshold",
        "headPose",
        "gazeOffset",
        "distraction",
        "dropped",
        "faceIou",
    ):
        assert field in frame
    assert 0.12 <= body["frames"][0]["earThreshold"] <= 0.22


def test_features_replay_respects_limit(client):
    body = client.get("/features/replay?scenario=normal&limit=25").json()
    assert len(body["frames"]) == 25
    assert body["summary"]["faces"] == 25


@pytest.mark.parametrize(
    "query",
    [
        "scenario=unknown",
        "scenario=normal&limit=0",
        "scenario=normal&limit=1001",
        "scenario=normal&calibrate=not-bool",
    ],
)
def test_features_replay_rejects_invalid_params(client, query):
    response = client.get(f"/features/replay?{query}")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_tools_endpoint_lists_manifest(client):
    response = client.get("/tools")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 8
    assert len(body["tools"]) == 8
    names = {tool["name"] for tool in body["tools"]}
    assert {
        "query_trip_context",
        "query_nearby_service_area",
        "query_driver_history",
        "send_voice_alert",
        "recommend_rest",
        "notify_emergency_contact",
        "save_disposal_record",
        "generate_trip_report",
    } == names


def test_evaluation_summary_counts_real_operations(client):
    client.post("/events", json=make_event("high"))
    client.post("/events", json=make_event("medium", offset_seconds=60))
    response = client.get("/evaluation/summary")
    assert response.status_code == 200
    body = response.json()
    assert body["events"] == 2
    assert body["byRisk"]["high"] == 1
    assert body["byRisk"]["medium"] == 1
    assert body["disposals"] == 2
    assert body["byBranch"]["escalate"] == 1
    assert body["byBranch"]["advise_rest"] == 1
    assert body["toolCalls"] >= 2
    assert body["knowledge"] >= 30
    assert body["llm"]["mode"] in {"offline", "deepseek"}


def test_demo_page_is_single_file_html(client):
    response = client.get("/demo")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    for marker in ("驾驶疲劳风险处置 Agent", "/events", "/features/replay", "/chat", "/tools"):
        assert marker in html
    assert "<script" in html and "<style" in html
    assert "cdn." not in html.lower()


def test_unknown_route_returns_structured_404(client):
    response = client.get("/definitely-not-exists")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "NOT_FOUND"
    assert body["error"]["message"]


def test_invalid_event_payload_returns_422_without_echo_of_secrets(client):
    payload = make_event("low")
    payload["features"]["perclos30s"] = 1.5
    response = client.post("/events", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert "LLM_API_KEY" not in str(body)
    assert body["error"]["details"]
    for item in body["error"]["details"]:
        assert set(item) == {"field", "message", "type"}


def test_accepts_chinese_payload_and_returns_json_utf8(client):
    payload = make_event("high")
    response = client.post("/events", json=payload)
    assert response.status_code == 200
    assert "reasons" in response.json()


def test_docs_openapi_available(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    for path in ("/events", "/chat", "/tools", "/features/replay", "/health"):
        assert path in paths
