"""RAG：知识库加载、BM25 召回、规则重排、来源标注、实时数据硬路由。"""

from __future__ import annotations

import pytest

from app.services.rag import (
    answer_question,
    get_knowledge_base,
    retrieve,
)
from helpers import VIN, make_event


def test_knowledge_base_has_at_least_30_documents():
    kb = get_knowledge_base()
    assert len(kb.docs) >= 30
    categories = {doc["category"] for doc in kb.docs}
    assert {"疲劳成因", "休息规范", "服务区", "法规", "咖啡因", "夜间高速", "应急处理", "误区"} <= categories
    for doc in kb.docs:
        assert doc["id"] and doc["title"] and doc["content"] and doc["source"]
        assert len(doc["content"]) >= 40


def test_retrieve_returns_top3_with_source_fields():
    hits = retrieve("夜间高速开车容易犯困怎么办？", top_k=3)
    assert 1 <= len(hits) <= 3
    for hit in hits:
        assert set(hit) == {"id", "title", "category", "source", "content", "score"}
        assert hit["source"]
    assert any(hit["category"] in {"夜间高速", "应急处理", "疲劳成因"} for hit in hits)
    scores = [hit["score"] for hit in hits]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_law_and_rest_question():
    hits = retrieve("连续驾驶多久需要休息？", top_k=3)
    categories = {hit["category"] for hit in hits}
    assert categories & {"法规", "休息规范"}


def test_answer_question_marks_sources():
    result = answer_question("咖啡因能缓解困意吗？")
    assert result["sources"]
    assert result["reply"].startswith("根据知识库：")
    assert "来源：" in result["reply"]
    for source in result["sources"]:
        assert source["title"] in result["reply"]


def test_answer_question_without_hit_says_unknown():
    # 用不含知识库常见字词的生僻串，确保 BM25 无命中
    result = answer_question("龘靐齉爩")
    assert result["sources"] == []
    assert "没有检索到" in result["reply"]
    assert "来源：" not in result["reply"]


def test_chat_knowledge_intent_uses_rag(client):
    response = client.post("/chat", json={"message": "连续驾驶多久需要休息？", "vin": VIN})
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "knowledge"
    assert body["toolCalls"] == []
    assert body["sources"]
    assert "来源：" in body["reply"]
    assert body["usedLlm"] is False


def test_chat_realtime_intent_uses_tools_not_rag(client):
    client.post("/events", json=make_event("high"))
    response = client.post(
        "/chat",
        json={"message": "我刚才这趟最近有几次疲劳事件？", "vin": VIN},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "data"
    assert body["sources"] == []
    names = [call["name"] for call in body["toolCalls"]]
    assert "query_trip_context" in names
    assert "根据工具数据" in body["reply"]


def test_chat_service_area_question_uses_tool(client):
    response = client.post("/chat", json={"message": "附近服务区在哪？", "vin": VIN})
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "data"
    names = [call["name"] for call in body["toolCalls"]]
    assert "query_nearby_service_area" in names
    assert body["sources"] == []
    assert "服务区" in body["reply"]


def test_chat_mixed_intent_combines_tools_and_knowledge(client, monkeypatch):
    from app.services import chat_service

    client.post("/events", json=make_event("high", offset_seconds=0))
    monkeypatch.setattr(
        chat_service,
        "classify_intent",
        lambda message: {"intent": "mixed", "method": "rule"},
    )
    monkeypatch.setattr(
        chat_service,
        "plan_tool_calls",
        lambda message, intent, vin, trip_id: (
            [{"name": "query_trip_context", "params": {"vin": VIN}}],
            "rule",
        ),
    )
    response = client.post(
        "/chat",
        json={"message": "我现在这趟疲劳风险怎么样，为什么需要休息？", "vin": VIN},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "mixed"
    assert body["toolCalls"]
    assert body["sources"]
    assert "根据工具数据" in body["reply"]
    assert "知识整理" in body["reply"]


def test_chat_no_data_is_honest(client):
    response = client.post(
        "/chat",
        json={"message": "这辆车最近有没有疲劳事件？", "vin": "LSVFA49J8N2999999"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "data"
    assert "没有找到" in body["reply"] or "0 条" in body["reply"]


def test_chat_rejects_empty_message(client):
    response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.parametrize("message", ["", "   "])
def test_answer_question_empty_query(message):
    result = answer_question(message)
    assert result["sources"] == []
