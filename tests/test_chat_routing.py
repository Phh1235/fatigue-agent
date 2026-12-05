"""意图分类/工具规划/LLM 路由：离线规则必须确定性，LLM 失败必须回退。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.tools.llm_router import (
    LLMError,
    classify_intent,
    classify_intent_rules,
    get_llm_stats,
    llm_complete,
    plan_tool_calls,
    plan_tools_rules,
    reset_llm_stats,
    tool_schemas,
)
from app.tools.registry import get_manifest
from helpers import VIN


@pytest.mark.parametrize(
    ("message", "intent"),
    [
        ("我这辆车最近有几次疲劳事件？", "data"),
        ("这趟当前风险状态", "data"),
        ("连续驾驶多久需要休息？", "knowledge"),
        ("咖啡因能替代睡眠吗？", "knowledge"),
        ("帮我提醒驾驶员休息一下", "write"),
        ("请通知紧急联系人，驾驶员严重疲劳", "write"),
        ("当前有什么风险，为什么需要休息？", "mixed"),
        ("", "knowledge"),
    ],
)
def test_classify_intent_rules_four_way(message, intent):
    result = classify_intent_rules(message)
    assert result["intent"] == intent
    assert result["method"] == "rule"
    assert result["reason"]


def test_classify_intent_offline_uses_rules():
    result = classify_intent("我这辆车最近有几次疲劳事件？")
    assert result["intent"] == "data"
    assert result["method"] == "rule"


def test_classify_intent_falls_back_when_llm_output_unparsable(monkeypatch):
    from app.tools import llm_router

    monkeypatch.setattr(llm_router, "get_settings", lambda: SimpleNamespace(llm_active=True))

    def _broken(*args, **kwargs):
        raise RuntimeError("模拟 LLM 调用失败")

    monkeypatch.setattr(llm_router, "llm_complete", _broken)
    result = llm_router.classify_intent("连续驾驶多久需要休息？")
    assert result["intent"] == "knowledge"
    assert result["method"] == "rule"
    assert "回退" in result["reason"]


def test_classify_intent_llm_override(monkeypatch):
    from app.tools import llm_router

    monkeypatch.setattr(llm_router, "get_settings", lambda: SimpleNamespace(llm_active=True))
    monkeypatch.setattr(
        llm_router, "llm_complete", lambda *a, **k: {"content": '{"intent": "mixed"}'}
    )
    result = llm_router.classify_intent("连续驾驶多久需要休息？")
    assert result == {"intent": "mixed", "method": "llm", "reason": "LLM 意图分类"}


def test_tool_schemas_match_manifest():
    schemas = tool_schemas()
    manifest_names = [tool["name"] for tool in get_manifest()["tools"]]
    assert len(schemas) == 8
    assert [item["function"]["name"] for item in schemas] == manifest_names
    for item in schemas:
        function = item["function"]
        assert item["type"] == "function"
        assert "适用" in function["description"] and "不适用" in function["description"]
        assert function["parameters"]["type"] == "object"
        assert function["parameters"]["properties"]


@pytest.mark.parametrize(
    ("message", "intent", "trip_id", "expected_tools"),
    [
        ("附近服务区在哪，能加油吗？", "data", None, ["query_nearby_service_area"]),
        ("查询历史驾驶记录", "data", None, ["query_driver_history"]),
        ("生成这趟行程报告", "write", "T20261205001", ["generate_trip_report"]),
        ("这趟当前风险状态", "data", None, ["query_trip_context"]),
        ("推荐一个休息点", "write", None, ["query_nearby_service_area", "recommend_rest"]),
        ("帮我提醒驾驶员注意安全", "write", None, ["send_voice_alert"]),
        ("通知紧急联系人司机需要帮助", "write", None, ["notify_emergency_contact"]),
        ("为什么夜间更容易疲劳？", "knowledge", None, []),
    ],
)
def test_plan_tools_rules_mapping(message, intent, trip_id, expected_tools):
    calls = plan_tools_rules(message, intent, VIN, trip_id)
    names = [call["name"] for call in calls]
    assert names == expected_tools, calls
    for call in calls:
        assert call["params"]
    if "query_nearby_service_area" in names:
        params = calls[0]["params"]
        assert params["radius_km"] == 30
        if "加油" in message:
            assert params["facilities"] == ["加油"]
    if "query_driver_history" in names:
        assert calls[0]["params"]["days"] == 30
    if "generate_trip_report" in names:
        assert calls[0]["params"]["trip_id"] == "T20261205001"


def test_plan_tool_calls_offline_returns_rule_method():
    calls, method = plan_tool_calls("我这趟最近有几次疲劳事件？", "data", VIN, None)
    assert method == "rule"
    assert calls and calls[0]["name"] == "query_trip_context"
    assert calls[0]["params"]["vin"] == VIN


def test_plan_tool_calls_falls_back_when_llm_fails(monkeypatch):
    from app.tools import llm_router

    monkeypatch.setattr(llm_router, "get_settings", lambda: SimpleNamespace(llm_active=True))
    monkeypatch.setattr(llm_router, "llm_complete", lambda *a, **k: (_ for _ in ()).throw(LLMError("网络失败")))
    calls, method = plan_tool_calls("附近服务区在哪？", "data", VIN, None)
    assert method == "rule"
    assert calls[0]["name"] == "query_nearby_service_area"


def test_plan_tool_calls_uses_llm_function_call(monkeypatch):
    from app.tools import llm_router

    monkeypatch.setattr(llm_router, "get_settings", lambda: SimpleNamespace(llm_active=True))
    monkeypatch.setattr(
        llm_router,
        "llm_complete",
        lambda *a, **k: {
            "content": "",
            "tool_calls": [
                {"function": {"name": "query_trip_context", "arguments": '{"vin": "x"}'}}
            ],
        },
    )
    calls, method = plan_tool_calls("这趟风险怎么样？", "data", VIN, None)
    assert method == "llm"
    assert calls == [{"name": "query_trip_context", "params": {"vin": "x"}}]


def test_llm_complete_disabled_raises():
    with pytest.raises(LLMError):
        llm_complete([{"role": "user", "content": "hi"}])


def test_llm_stats_shape():
    reset_llm_stats()
    stats = get_llm_stats()
    assert stats["calls"] == 0
    assert stats["errors"] == 0
    assert stats["mode"] == "offline"
    assert stats["avgLatencyMs"] == 0.0


def test_manifest_permissions_cover_contract():
    manifest = {tool["name"]: tool for tool in get_manifest()["tools"]}
    assert manifest["notify_emergency_contact"]["allowedBranches"] == ["escalate"]
    assert manifest["recommend_rest"]["allowedBranches"] == ["advise_rest"]
    assert set(manifest["send_voice_alert"]["allowedBranches"]) == {"advise_rest", "escalate"}
    for tool in manifest.values():
        assert tool["description"] and tool["usage"] and tool["notUsage"]
        assert isinstance(tool["readOnly"], bool)
        assert isinstance(tool["idempotent"], bool)
        assert tool["paramsSchema"]["type"] == "object"


def test_manifest_has_eight_unique_tools():
    tools = get_manifest()["tools"]
    names = [tool["name"] for tool in tools]
    assert len(names) == 8
    assert len(set(names)) == 8
