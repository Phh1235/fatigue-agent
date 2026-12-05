"""问答服务：意图路由（实时数据强制走工具 / 知识走 RAG / 混合两者）→ 工具执行 → 组答。

离线模式完全确定性（规则路由 + 模板组答），开 LLM 时只让模型做意图/工具选择与措辞，
所有数值与事实仍来自工具结果与知识库；模型失败自动回退离线链路。
"""

from __future__ import annotations

import json
import secrets
import time
from typing import Any

from sqlalchemy.orm import Session

from app.config import get_settings
from app.services.rag import answer_question
from app.tools.llm_router import LLMError, classify_intent, get_llm_stats, llm_complete, plan_tool_calls
from app.tools.registry import call_tool

RISK_LABELS = {"high": "高危", "medium": "中危", "low": "低危"}

_KNOWLEDGE_PREFIXES = ("根据知识库：",)


def _risk_label(level: str | None) -> str:
    return RISK_LABELS.get(str(level or ""), str(level or "未知"))


def _summarize_tool(result: dict[str, Any]) -> str:
    name = result.get("name", "")
    if not result.get("ok"):
        error = result.get("error") or {}
        message = error.get("message") or error.get("code") or "未知错误"
        return f"工具 {name} 调用失败：{message}"
    data = result.get("data") or {}
    if name == "query_trip_context":
        if not data.get("eventCount"):
            return "当前没有找到与这辆车/这条行程匹配的疲劳事件记录。"
        by_risk = data.get("byRisk") or {}
        latest = data.get("latestEvent") or {}
        parts = [
            f"共 {data.get('eventCount')} 条疲劳事件（高危 {by_risk.get('high', 0)}，"
            f"中危 {by_risk.get('medium', 0)}，低危 {by_risk.get('low', 0)}）"
        ]
        if latest:
            parts.append(
                f"最近一条是{_risk_label(latest.get('riskLevel'))}，风险分 {latest.get('riskScore')}，"
                f"触发时间 {latest.get('timestamp')}"
            )
            reasons = latest.get("reasons") or []
            if reasons:
                parts.append("触发原因：" + "；".join(str(r) for r in reasons[:3]))
        return "；".join(parts) + "。"
    if name == "query_nearby_service_area":
        areas = data.get("areas") or []
        if not areas:
            return data.get("note") or "附近没有符合条件服务区。"
        nearest = areas[0]
        facilities = "、".join(nearest.get("facilities") or [])
        text = (
            f"{data.get('radiusKm')} 公里内有 {data.get('count')} 个服务区，最近的是 "
            f"{nearest.get('name')}（{nearest.get('distanceKm')} 公里，{nearest.get('road')}，"
            f"设施：{facilities}）。"
        )
        if data.get("datasetNote"):
            text += "（服务区距离来自演示静态数据）"
        return text
    if name == "query_driver_history":
        if not data.get("totalEvents"):
            return data.get("note") or "查询窗口内没有疲劳事件记录。"
        by_risk = data.get("byRisk") or {}
        top = data.get("topReasons") or []
        text = (
            f"最近 {data.get('days')} 天共 {data.get('totalEvents')} 条事件"
            f"（高危 {by_risk.get('high', 0)}，中危 {by_risk.get('medium', 0)}），"
            f"最高 PERCLOS为 {data.get('maxPerclos30s')}。"
        )
        if top:
            text += f"主要触发原因：{top[0].get('reason')}。"
        return text
    if name == "send_voice_alert":
        return f"已向车辆发送{data.get('level')}级语音提醒（演示环境仅记录动作）。"
    if name == "recommend_rest":
        return f"已给出休息建议：前往 {data.get('location')}，休息 20 分钟以上（咖啡因不能替代睡眠）。"
    if name == "notify_emergency_contact":
        return f"已向紧急联系人发送通知（{data.get('contact')}，演示环境仅记录动作）。"
    if name == "save_disposal_record":
        return f"处置记录已保存（事件 {data.get('eventId')}，状态 {data.get('status')}）。"
    if name == "generate_trip_report":
        return (
            f"行程报告已生成（行程 {data.get('tripId')}，数字校验"
            f"{'通过' if data.get('numberCheckPassed') else '未通过'}）。"
        )
    return json.dumps(data, ensure_ascii=False)[:200]


def _strip_knowledge_prefix(reply: str) -> str:
    for prefix in _KNOWLEDGE_PREFIXES:
        if reply.startswith(prefix):
            return reply[len(prefix) :]
    return reply


def compose_offline_reply(
    intent: str,
    tool_results: list[dict[str, Any]],
    rag_reply: str | None,
    vin: str | None,
    trip_id: str | None,
) -> str:
    """离线模板组答：数据来自工具结果，知识来自 RAG，二者都不编造。"""
    tool_text = "".join(_summarize_tool(result) for result in tool_results)
    if intent == "knowledge":
        return rag_reply or "知识库里没有检索到相关内容；为避免编造，本次不做推测回答。"
    if intent == "write":
        if not tool_results:
            return "没有执行任何写操作：请说明要提醒、通知还是生成报告，并提供车辆 vin 或行程 id。"
        return "已执行：" + tool_text + "写操作已记入工具审计（tool_audit），演示环境不会真实发送短信或驱动车机。"
    if intent == "mixed":
        knowledge = _strip_knowledge_prefix(rag_reply or "")
        prefix = "根据工具数据：" if tool_text else ""
        return f"{prefix}{tool_text}" + (f"知识整理：{knowledge}" if knowledge else "")
    if tool_results:
        return "根据工具数据：" + tool_text
    target = trip_id or vin or "当前车辆/行程"
    return f"没有找到 {target} 对应的数据记录；请确认 vin 或 tripId，或先通过 /events 上报事件。"


def _llm_compose(message: str, intent: str, tool_results: list[dict[str, Any]], sources: list[dict[str, Any]]) -> str:
    settings = get_settings()
    if not settings.llm_active:
        raise LLMError("LLM 未启用")
    evidence: dict[str, Any] = {
        "intent": intent,
        "toolResults": [
            {"name": r.get("name"), "ok": r.get("ok"), "data": r.get("data"), "error": r.get("error")}
            for r in tool_results
        ],
        "knowledge": [{k: s.get(k) for k in ("id", "title", "source", "content")} for s in sources],
    }
    system = (
        "你是「驾驶疲劳风险处置 Agent」的问答助手。规则：\n"
        "1. 只依据下方 CONTEXT 中的工具结果和知识库片段回答，禁止编造任何实时数据或数值；\n"
        "2. 实时数据（事件、风险、服务区、报告）必须来自工具结果，没有数据就如实说没有；\n"
        "3. 知识类内容必须标注来源，格式「来源：标题」；\n"
        "4. 不要暴露接口地址、密钥、内部实现；用简洁中文回答，不超过 200 字。\n"
        f"CONTEXT:\n{json.dumps(evidence, ensure_ascii=False)[:4000]}"
    )
    result = llm_complete(
        [{"role": "system", "content": system}, {"role": "user", "content": message}],
        temperature=0.2,
        max_tokens=320,
    )
    content = (result.get("content") or "").strip()
    if not content:
        raise LLMError("LLM 返回空内容")
    return content


def chat(
    session: Session,
    message: str,
    vin: str | None = None,
    trip_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """一次问答：返回与 schemas.ChatOut 对齐的 dict。"""
    started = time.perf_counter()
    settings = get_settings()
    sid = session_id or f"S{secrets.token_hex(6)}"
    classified = classify_intent(message)
    intent = classified["intent"]
    intent_method = classified.get("method", "rule")
    used_llm = intent_method == "llm"

    tool_results: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    rag_reply: str | None = None
    plan_method = "rule"

    if intent == "knowledge":
        knowledge = answer_question(message)
        rag_reply = knowledge["reply"]
        sources = knowledge["sources"]
    else:
        calls, plan_method = plan_tool_calls(message, intent, vin, trip_id)
        used_llm = used_llm or plan_method == "llm"
        if not calls and intent in ("data", "mixed") and (vin or trip_id):
            calls = [
                {
                    "name": "query_trip_context",
                    "params": {k: v for k, v in (("vin", vin), ("trip_id", trip_id)) if v},
                }
            ]
        for call in calls:
            result = call_tool(
                session,
                call["name"],
                call.get("params") or {},
                branch=None,
                event_id=call.get("eventId"),
                actor="chat",
            )
            tool_results.append({"name": call["name"], "params": call.get("params") or {}, **result})
        if intent == "mixed":
            knowledge = answer_question(message)
            rag_reply = knowledge["reply"]
            sources = knowledge["sources"]

    offline_reply = compose_offline_reply(intent, tool_results, rag_reply, vin, trip_id)
    reply = offline_reply
    if settings.llm_active and (tool_results or sources):
        try:
            reply = _llm_compose(message, intent, tool_results, sources)
            used_llm = True
        except LLMError:
            reply = offline_reply
            used_llm = used_llm and False

    return {
        "reply": reply,
        "intent": intent,
        "toolCalls": [
            {
                "name": r.get("name"),
                "params": r.get("params") or {},
                "ok": bool(r.get("ok")),
                "error": r.get("error"),
                "auditId": r.get("auditId"),
                "idempotentReuse": bool(r.get("idempotentReuse", False)),
            }
            for r in tool_results
        ],
        "sources": sources,
        "sessionId": sid,
        "usedLlm": used_llm,
        "intentMethod": intent_method,
        "planMethod": plan_method,
        "latencyMs": round((time.perf_counter() - started) * 1000, 1),
        "llmStats": get_llm_stats(),
    }
