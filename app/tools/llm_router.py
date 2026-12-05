"""意图识别与 LLM 路由：规则优先、LLM 增强；无 key 时完全离线可用。

设计原则：
- 意图分类与工具选择不依赖大模型：offline 用确定性规则，保证评测可复现；
- 开了 LLM_ENABLED 且有 key 时，仅让模型做「意图分类 / function calling 选工具」，
  真正的数值与事实仍来自工具和知识库，LLM 不参与判级、不编造数据。
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from app.config import get_settings
from app.tools.registry import get_manifest

INTENTS = ("knowledge", "data", "mixed", "write")

# ---------------------------------------------------------------- 规则分类
_REALTIME = [
    "我的", "我现在", "当前", "这趟", "本次", "最近", "刚才", "现在", "实时",
    "还有多远", "服务区在哪", "多久到", "今天", "查询", "查一下", "查查",
    "统计", "事件", "报告", "风险", "状态", "疲劳程度", "有没有疲劳", "这辆车",
    "行驶", "路况", "还剩",
]
_KNOWLEDGE = [
    "为什么", "怎么", "如何", "正确做法", "正确", "规定", "法规", "建议", "注意",
    "是什么", "原理", "误区", "多久休息", "咖啡因", "连续驾驶", "夜间", "应急",
    "休息多久", "能不能", "可以吗", "有效", "危害", "症状", "标准", "研究",
]
_WRITE = ["提醒", "通知", "保存", "记录", "发送", "呼叫", "联系", "播报", "生成报告"]


def _count_hits(message: str, words: list[str]) -> int:
    return sum(1 for word in words if word in message)


def classify_intent_rules(message: str) -> dict[str, Any]:
    """确定性规则分类，返回 {"intent", "method", "reason"}。"""
    text = str(message or "")
    data_hits = _count_hits(text, _REALTIME)
    know_hits = _count_hits(text, _KNOWLEDGE)
    write_hits = _count_hits(text, _WRITE)
    write_command = bool(
        re.search(r"(帮我|请|你|给我).{0,6}(提醒|通知|发送|呼叫|播报|记录|保存)", text)
        or re.search(r"生成.{0,6}报告", text)
        or re.search(r"保存.{0,6}(记录|处置)", text)
        or re.search(r"(通知|呼叫).{0,6}(联系人|家属|家人|救援)", text)
    )
    if write_command and (write_hits or re.search(r"生成.{0,6}报告", text)):
        return {"intent": "write", "method": "rule", "reason": "出现写操作指令（提醒/通知/保存/生成报告）"}
    if data_hits and know_hits:
        return {"intent": "mixed", "method": "rule", "reason": f"实时数据词 {data_hits} 个 + 知识词 {know_hits} 个"}
    if data_hits:
        return {"intent": "data", "method": "rule", "reason": f"命中实时数据词 {data_hits} 个"}
    if know_hits:
        return {"intent": "knowledge", "method": "rule", "reason": f"命中知识词 {know_hits} 个"}
    return {"intent": "knowledge", "method": "rule", "reason": "未命中实时/写操作特征，按知识问答处理"}


def _llm_messages_for_intent(message: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是驾驶疲劳风险助手的前置路由器。把用户问题分类为以下四类之一，只输出 JSON：\n"
                '{"intent": "knowledge|data|mixed|write"}\n'
                "- knowledge：疲劳原理、法规、休息建议、误区等静态知识；\n"
                "- data：车辆/行程/事件的实时或历史数据（我的风险、最近事件、服务区距离、报告等）；\n"
                "- mixed：既要实时数据又要知识解释；\n"
                "- write：要求执行提醒、通知、保存记录、生成报告等动作。\n"
                "不要输出其他内容。"
            ),
        },
        {"role": "user", "content": message},
    ]


def classify_intent(message: str) -> dict[str, Any]:
    """规则分类；LLM 可用时用模型修正，失败自动回退规则。"""
    rule = classify_intent_rules(message)
    settings = get_settings()
    if not settings.llm_active:
        return rule
    try:
        result = llm_complete(_llm_messages_for_intent(message), temperature=0.0, max_tokens=60)
        raw = (result.get("content") or "").strip()
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            intent = json.loads(match.group(0)).get("intent")
            if intent in INTENTS:
                return {"intent": intent, "method": "llm", "reason": "LLM 意图分类"}
    except Exception as exc:  # noqa: BLE001 - 路由失败必须回退
        rule["reason"] = f"{rule['reason']}；LLM 意图分类失败已回退：{exc}"
    return rule


# --------------------------------------------------------- 工具规划（规则）
def _find_facilities(message: str) -> list[str]:
    found = []
    for facility in ("加油", "充电", "餐饮", "卫生间", "停车"):
        if facility in message:
            found.append(facility)
    return found


def plan_tools_rules(message: str, intent: str, vin: str | None, trip_id: str | None) -> list[dict[str, Any]]:
    """离线规则选工具：返回 [{"name": ..., "params": {...}}]。"""
    if intent in ("knowledge",):
        return []
    text = str(message or "")
    calls: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(name: str, params: dict[str, Any]) -> None:
        if name not in seen:
            seen.add(name)
            calls.append({"name": name, "params": params})

    want_report = "报告" in text and ("生成" in text or "出一份" in text or "来一份" in text or "看" in text)
    want_area = any(k in text for k in ("服务区", "停车区", "休息点", "周边"))
    want_history = any(k in text for k in ("历史", "最近几天", "多少次", "记录", "最近一次", "频繁"))
    want_context = any(k in text for k in ("这趟", "当前", "现在", "我的", "风险", "状态", "疲劳", "最近")) or (
        intent == "data" and not (want_report or want_area or want_history)
    )
    want_voice = intent == "write" and any(k in text for k in ("提醒", "播报", "语音", "告警"))
    want_notify = intent == "write" and any(k in text for k in ("通知", "联系人", "家属", "家人", "求援", "呼叫"))
    want_rest = intent == "write" and any(k in text for k in ("休息", "建议", "推荐"))

    if want_report:
        if trip_id:
            add("generate_trip_report", {"trip_id": trip_id})
        elif vin:
            add("query_trip_context", {"vin": vin})
    if want_area:
        params: dict[str, Any] = {"radius_km": 30}
        if vin:
            params["vin"] = vin
        facilities = _find_facilities(text)
        if facilities:
            params["facilities"] = facilities
        add("query_nearby_service_area", params)
    if want_history:
        params = {"days": 30}
        if vin:
            params["vin"] = vin
        add("query_driver_history", params)
    if want_context and not want_report:
        params = {}
        if trip_id:
            params["trip_id"] = trip_id
        if vin:
            params["vin"] = vin
        add("query_trip_context", params)
    if want_voice and vin:
        add("send_voice_alert", {"vin": vin, "level": "medium" if "轻度" in text else "high"})
    if want_notify and vin:
        add("notify_emergency_contact", {"vin": vin, "reason": text[:120]})
    if want_rest and vin:
        add("recommend_rest", {"vin": vin})
    return calls


# ------------------------------------------------------ LLM function calling
def tool_schemas() -> list[dict[str, Any]]:
    """把 tool_manifest.json 转成 OpenAI/DeepSeek function calling schema。"""
    schemas = []
    for tool in get_manifest()["tools"]:
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": f"{tool['description']} 适用：{tool['usage']} 不适用：{tool['notUsage']}",
                    "parameters": tool["paramsSchema"],
                },
            }
        )
    return schemas


def plan_tool_calls(message: str, intent: str, vin: str | None, trip_id: str | None) -> tuple[list[dict[str, Any]], str]:
    """返回 (tool_calls, method)。LLM 可用时尝试 function calling，失败/为空回退规则。"""
    settings = get_settings()
    if settings.llm_active and intent != "knowledge":
        context_parts = []
        if vin:
            context_parts.append(f"vin={vin}")
        if trip_id:
            context_parts.append(f"trip_id={trip_id}")
        system_prompt = (
            "你是驾驶疲劳风险助手的工具选择器。根据用户问题与上下文选择最合适的工具调用，"
            "参数必须符合 schema。规则：\n"
            "1) 实时数据/状态/报告类问题必须调用工具，不得直接回答数据；知识解释类问题不要调用工具。\n"
            "2) 复合问题可以一次选择 1-3 个工具（如「生成报告并提醒休息」= 生成报告 + 语音提醒 + 休息建议；"
            "「通知家属并播报」= 语音 + 紧急联系人；「当前风险，附近有服务区吗」= 上下文 + 服务区）。\n"
            "3) 写操作必须选对应的写工具：提醒/播报→send_voice_alert；通知家属/紧急联系人→notify_emergency_contact；"
            "推荐休息→recommend_rest；生成报告→generate_trip_report。写类意图至少要有一个写工具，不能只查状态。\n"
            "4) 参数习惯：附近/服务区半径用 radius_km=30；用户提到加油/充电/餐饮/卫生间/停车时写入 facilities；"
            "提醒类默认 level=high，用户说「轻度/轻一点」用 medium；通知紧急联系人必须给出 reason；"
            "有 trip_id 时报告和上下文查询都传 trip_id。\n"
            "5) 没有 trip_id 但要「看报告/生成报告」时，先调用 query_trip_context 查这趟数据；"
            "问题里同时出现「最近一次/历史」时加选 query_driver_history。\n"
            "6) 服务区/休息点/周边设施问题调 query_nearby_service_area；若同时问车辆状态、当前风险或这趟数据，"
            "再加 query_trip_context。\n"
            "7) 历史/最近一次/记录类问题调 query_driver_history；若同时问这辆车当前情况，再加 query_trip_context。\n"
            "8) 「提醒休息」类同时调 send_voice_alert + recommend_rest；若还提到休息点/服务区，再加 "
            "query_nearby_service_area。\n"
            "9) 生成报告且问题含「最近一次/历史」时，generate_trip_report 之外再加 query_driver_history。\n"
            "示例（用户 → 工具调用）：\n"
            "- 这辆车最近的疲劳记录 → query_driver_history（days=30）+ query_trip_context\n"
            "- 这辆车现在附近有服务区吗 → query_nearby_service_area（radius_km=30）+ query_trip_context\n"
            "- 生成报告并提醒驾驶员休息 → query_trip_context + send_voice_alert（level=high）+ recommend_rest\n"
            "- 生成最近一次行程报告 → generate_trip_report + query_driver_history\n"
            "- 帮我提醒并推荐休息点 → send_voice_alert（level=high）+ recommend_rest + query_nearby_service_area（radius_km=30）\n"
            "- 帮我通知家属并播报安全提醒 → notify_emergency_contact（reason）+ send_voice_alert（level=high）\n"
            f"已知上下文：{', '.join(context_parts) or '无'}。"
        )
        try:
            result = llm_complete(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message},
                ],
                tools=tool_schemas(),
                tool_choice="auto",
                temperature=0.0,
                max_tokens=400,
            )
            calls = []
            for item in result.get("tool_calls") or []:
                function = item.get("function") or {}
                name = function.get("name")
                if not name:
                    continue
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                if vin and "vin" in (get_manifest_tool_props(name) or {}) and "vin" not in arguments:
                    arguments["vin"] = vin
                if trip_id and "trip_id" in (get_manifest_tool_props(name) or {}) and "trip_id" not in arguments:
                    arguments["trip_id"] = trip_id
                calls.append({"name": name, "params": arguments})
            if calls:
                # 参数兜底补齐：LLM 漏填时用规则规划的同名工具参数（如 radius_km/facilities）补齐，
                # 只补缺省值、不覆盖 LLM 给出的参数，保证「选择由 LLM 决定、必备参数不丢失」。
                rule_calls = plan_tools_rules(message, intent, vin, trip_id)
                rule_params = {call["name"]: call["params"] for call in rule_calls}
                for call in calls:
                    defaults = rule_params.get(call["name"]) or {}
                    for key, value in defaults.items():
                        call["params"].setdefault(key, value)
                return calls, "llm"
        except Exception:  # noqa: BLE001 - 回退规则规划
            pass
    return plan_tools_rules(message, intent, vin, trip_id), "rule"


def get_manifest_tool_props(name: str) -> dict[str, Any] | None:
    for tool in get_manifest()["tools"]:
        if tool["name"] == name:
            return tool["paramsSchema"].get("properties", {})
    return None


# ------------------------------------------------------------ LLM 底层调用
LLM_STATS: dict[str, Any] = {
    "calls": 0,
    "errors": 0,
    "promptTokens": 0,
    "completionTokens": 0,
    "totalLatencyMs": 0.0,
    "mode": "offline",
}


def reset_llm_stats() -> None:
    LLM_STATS.update(
        {"calls": 0, "errors": 0, "promptTokens": 0, "completionTokens": 0, "totalLatencyMs": 0.0, "mode": "offline"}
    )


def get_llm_stats() -> dict[str, Any]:
    settings = get_settings()
    stats = dict(LLM_STATS)
    stats["mode"] = settings.llm_mode
    stats["avgLatencyMs"] = round(stats["totalLatencyMs"] / stats["calls"], 1) if stats["calls"] else 0.0
    return stats


class LLMError(RuntimeError):
    """LLM 调用失败（调用方需回退规则模式）。"""


def llm_complete(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 400,
) -> dict[str, Any]:
    settings = get_settings()
    if not settings.llm_active:
        raise LLMError("LLM 未启用（LLM_ENABLED=false 或无 API key）")
    payload: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {settings.llm_api_key}", "Content-Type": "application/json"}
    started = time.perf_counter()
    LLM_STATS["mode"] = "deepseek"
    LLM_STATS["calls"] += 1
    last_exc: Exception | None = None
    for attempt in range(max(0, settings.llm_max_retries) + 1):
        try:
            with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
                response = client.post(url, headers=headers, json=payload)
            latency = (time.perf_counter() - started) * 1000
            LLM_STATS["totalLatencyMs"] += latency
            if response.status_code >= 400:
                raise LLMError(f"LLM HTTP {response.status_code}: {response.text[:300]}")
            body = response.json()
            usage = body.get("usage") or {}
            LLM_STATS["promptTokens"] += int(usage.get("prompt_tokens") or 0)
            LLM_STATS["completionTokens"] += int(usage.get("completion_tokens") or 0)
            choice = (body.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            return {
                "content": message.get("content") or "",
                "tool_calls": message.get("tool_calls") or [],
                "usage": usage,
                "model": body.get("model") or settings.llm_model,
                "latencyMs": round(latency, 1),
            }
        except LLMError as exc:
            last_exc = exc
        except Exception as exc:  # noqa: BLE001 - 网络错误统一重试
            last_exc = exc
        if attempt < max(0, settings.llm_max_retries):
            time.sleep(1.0 + attempt)
    LLM_STATS["errors"] += 1
    raise LLMError(str(last_exc) if last_exc else "LLM 调用失败")
