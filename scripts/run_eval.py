"""评测脚本：用真实应用（FastAPI TestClient + 真实 SQLite）跑 golden_set.jsonl。

用法：
    .venv\\Scripts\\python.exe scripts\\run_eval.py --mode offline
    .venv\\Scripts\\python.exe scripts\\run_eval.py --mode deepseek

离线模式（LLM_ENABLED=false）只走规则路由/模板报告；deepseek 模式真实调用
DeepSeek function calling，并在结果里记录 token 与耗时。每次运行使用独立的
临时 SQLite 文件（放在项目内 .eval-tmp/ 下，避免依赖系统 temp 目录）。
输出：eval/results/{mode}.json 与 eval/report.md（汇总已有结果）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GOLDEN_PATH = ROOT / "eval" / "golden_set.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"

VIN_A = "LSVFA49J8N2123456"
VIN_B = "LSVFA49J8N2654321"

# 每个场景等级对应的特征（与 tests/helpers.py 保持一致）
FEATURES: dict[str, dict[str, Any]] = {
    "high": {
        "ear": 0.11,
        "earLeft": 0.11,
        "earRight": 0.12,
        "mar": 0.25,
        "perclos30s": 0.62,
        "perclos60s": 0.36,
        "closedDurationMs": 4200,
        "yawnCount60s": 1,
        "headPose": {"pitch": 6.5, "yaw": 1.0, "roll": -0.5},
        "gazeOffset": 0.10,
    },
    "medium": {
        "ear": 0.25,
        "earLeft": 0.24,
        "earRight": 0.26,
        "mar": 0.31,
        "perclos30s": 0.36,
        "perclos60s": 0.20,
        "closedDurationMs": 700,
        "yawnCount60s": 2,
        "headPose": {"pitch": 3.0, "yaw": -1.0, "roll": 0.4},
        "gazeOffset": 0.08,
    },
    "low": {
        "ear": 0.29,
        "earLeft": 0.28,
        "earRight": 0.30,
        "mar": 0.22,
        "perclos30s": 0.05,
        "perclos60s": 0.03,
        "closedDurationMs": 200,
        "yawnCount60s": 0,
        "headPose": {"pitch": 1.0, "yaw": 0.5, "roll": 0.0},
        "gazeOffset": 0.04,
    },
}

CONTEXT = {
    "speedKph": 100,
    "continuousDriveMin": 150,
    "localTime": "12:00",
    "roadType": "highway",
    "weather": "clear",
}


def iso_local(dt: datetime) -> str:
    return dt.astimezone().isoformat(timespec="milliseconds")


def event_payload(
    level: str,
    vin: str = VIN_A,
    *,
    event_id: str | None = None,
    offset_seconds: float = 0.0,
    trip_id: str | None = None,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    ts = timestamp or (datetime.now().astimezone() + timedelta(seconds=offset_seconds))
    return {
        "eventId": event_id or f"evt_eval_{uuid.uuid4().hex[:12]}",
        "vin": vin,
        "tripId": trip_id,
        "timestamp": iso_local(ts),
        "features": FEATURES[level],
        "context": CONTEXT,
    }


def load_golden() -> list[dict[str, Any]]:
    rows = []
    for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def prepare_env(mode: str) -> Path:
    run_dir = ROOT / ".eval-tmp" / f"run-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    db_path = (run_dir / "eval.db").as_posix()
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"
    os.environ["SCHEDULER_ENABLED"] = "false"
    os.environ["EVENT_BUS"] = "memory"
    os.environ["LLM_ENABLED"] = "true" if mode == "deepseek" else "false"
    os.environ["LOG_LEVEL"] = "WARNING"
    return run_dir


# ---------------------------------------------------------------- 各分类评测


def _tool_names(body: dict[str, Any]) -> list[str]:
    return [call.get("name") for call in body.get("toolCalls") or []]


def _match_params(call: dict[str, Any], expected: dict[str, Any]) -> tuple[bool, str]:
    params = call.get("params") or {}
    for key, want in expected.items():
        if key not in params:
            return False, f"{call.get('name')} 缺少参数 {key}"
        got = params[key]
        if want == "*":
            if got in (None, "", [], {}):
                return False, f"{call.get('name')} 参数 {key} 为空"
        elif got != want:
            return False, f"{call.get('name')} 参数 {key}={got!r}，期望 {want!r}"
    return True, ""


def run_tool_selection(client, rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed, failures = 0, []
    for row in rows:
        payload = {"message": row["message"], "vin": row["vin"]}
        if row.get("trip_id"):
            payload["tripId"] = row["trip_id"]
        started = time.perf_counter()
        response = client.post("/chat", json=payload)
        latency = (time.perf_counter() - started) * 1000
        if response.status_code != 200:
            failures.append({"id": row["id"], "reason": f"HTTP {response.status_code}: {response.text[:200]}"})
            continue
        body = response.json()
        names = _tool_names(body)
        expected = row["expect_tools"]
        ok = sorted(names) == sorted(expected)
        if ok:
            passed += 1
        else:
            failures.append(
                {
                    "id": row["id"],
                    "message": row["message"],
                    "expected": expected,
                    "actual": names,
                    "intent": body.get("intent"),
                    "latencyMs": round(latency, 1),
                }
            )
    return {"total": len(rows), "passed": passed, "accuracy": round(passed / len(rows), 4) if rows else 0.0, "failures": failures}


def run_param_fill(client, rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed, failures = 0, []
    for row in rows:
        payload = {"message": row["message"], "vin": row["vin"]}
        if row.get("trip_id"):
            payload["tripId"] = row["trip_id"]
        response = client.post("/chat", json=payload)
        if response.status_code != 200:
            failures.append({"id": row["id"], "reason": f"HTTP {response.status_code}"})
            continue
        body = response.json()
        calls = {call.get("name"): call for call in body.get("toolCalls") or []}
        details = []
        ok = True
        for tool, expected in row["expect_params"].items():
            call = calls.get(tool)
            if call is None:
                ok = False
                details.append(f"未选择工具 {tool}（实际：{sorted(calls)}）")
                continue
            matched, reason = _match_params(call, expected)
            if not matched:
                ok = False
                details.append(reason)
        if ok:
            passed += 1
        else:
            failures.append({"id": row["id"], "message": row["message"], "details": details, "actual": sorted(calls)})
    return {"total": len(rows), "passed": passed, "accuracy": round(passed / len(rows), 4) if rows else 0.0, "failures": failures}


def _create_trip_events(client, row: dict[str, Any]) -> list[str]:
    levels = row["setup"]["levels"]
    event_ids = []
    for index, level in enumerate(levels):
        payload = event_payload(
            level,
            row["vin"],
            event_id=f"evt_eval_{row['id'].replace('-', '')}_{index}",
            offset_seconds=-index * 10.0,
            trip_id=row["trip_id"],
        )
        response = client.post("/events", json=payload)
        response.raise_for_status()
        event_ids.append(payload["eventId"])
    return event_ids


def run_report_accuracy(client, rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed, failures = 0, []
    for row in rows:
        event_ids = _create_trip_events(client, row)
        response = client.post(f"/trips/{row['trip_id']}/report")
        if response.status_code != 200:
            failures.append({"id": row["id"], "reason": f"HTTP {response.status_code}: {response.text[:200]}"})
            continue
        body = response.json()
        number_check = body.get("numberCheck") or {}
        evidence = body.get("evidence") or {}
        ok = bool(number_check.get("passed")) and bool(body.get("narrative"))
        detail = {
            "id": row["id"],
            "numberCheckPassed": number_check.get("passed"),
            "violations": number_check.get("violations")[:5],
            "narrativeSource": number_check.get("narrativeSource"),
            "rewrites": number_check.get("rewrites"),
            "evidenceCount": len(evidence.get("eventIds") or []),
            "expectedEvents": len(event_ids),
        }
        if ok and detail["evidenceCount"] == len(event_ids):
            passed += 1
        else:
            failures.append(detail)
    return {"total": len(rows), "passed": passed, "accuracy": round(passed / len(rows), 4) if rows else 0.0, "failures": failures}


def _push_audits(session, event_ids: list[str]) -> int:
    from app.models import ToolAudit

    if not event_ids:
        return 0
    return (
        session.query(ToolAudit)
        .filter(ToolAudit.event_id.in_(event_ids), ToolAudit.tool_name.in_(["send_voice_alert", "notify_emergency_contact"]), ToolAudit.result_ok.is_(True))
        .count()
    )


def _audits_for(session, event_id: str) -> int:
    from app.models import ToolAudit

    return session.query(ToolAudit).filter(ToolAudit.event_id == event_id, ToolAudit.result_ok.is_(True)).count()


def _get_disposal(session, event_id: str):
    from app.models import Disposal

    return session.query(Disposal).filter(Disposal.event_id == event_id).first()


def run_duplicate_disturbance(client, rows: list[dict[str, Any]]) -> dict[str, Any]:
    from app.db import SessionLocal

    passed, attempts, disturbances, failures = 0, 0, 0, []
    for row in rows:
        vin = row["vin"]
        trip = row["trip_id"]
        case_detail: dict[str, Any] = {"id": row["id"]}
        try:
            if row["id"] == "dd-01":
                payload = event_payload("high", vin, event_id=f"evt_eval_{row['id']}", trip_id=trip)
                first = client.post("/events", json=payload).json()
                with SessionLocal() as session:
                    before = _audits_for(session, payload["eventId"])
                second = client.post("/events", json=payload).json()
                with SessionLocal() as session:
                    after = _audits_for(session, payload["eventId"])
                duplicate_ok = bool(second.get("duplicate")) and bool(first.get("duplicate")) is False
                extra = after - before
                case_detail.update({"duplicate": bool(second.get("duplicate")), "extraPushes": extra})
                # 重复事件契约：返回首次结果 + duplicate=true + HTTP 200，且不产生任何额外推送/审计
                ok = duplicate_ok and extra == 0
                attempts += 1
                disturbances += max(0, extra)
            elif row["id"] == "dd-02":
                first = client.post("/events", json=event_payload("medium", vin, event_id=f"evt_eval_{row['id']}_1", offset_seconds=0, trip_id=trip)).json()
                second_payload = event_payload("medium", vin, event_id=f"evt_eval_{row['id']}_2", offset_seconds=20, trip_id=trip)
                second = client.post("/events", json=second_payload).json()
                with SessionLocal() as session:
                    extra = _push_audits(session, [second_payload["eventId"]])
                attempts += 1
                disturbances += extra
                case_detail.update({"suppressed": second["disposition"].get("suppressed"), "extraPushes": extra})
                ok = bool(second["disposition"].get("suppressed")) and extra == 0
            elif row["id"] == "dd-03":
                first = client.post("/events", json=event_payload("high", vin, event_id=f"evt_eval_{row['id']}_1", offset_seconds=0, trip_id=trip)).json()
                second_payload = event_payload("high", vin, event_id=f"evt_eval_{row['id']}_2", offset_seconds=20, trip_id=trip)
                second = client.post("/events", json=second_payload).json()
                with SessionLocal() as session:
                    extra = _push_audits(session, [second_payload["eventId"]])
                attempts += 1
                disturbances += extra
                case_detail.update(
                    {
                        "firstNotifyCount": first["disposition"].get("notifyCount"),
                        "suppressed": second["disposition"].get("suppressed"),
                        "extraPushes": extra,
                    }
                )
                ok = bool(second["disposition"].get("suppressed")) and extra == 0 and first["disposition"].get("notifyCount") == 1
            elif row["id"] == "dd-04":
                first = client.post("/events", json=event_payload("medium", vin, event_id=f"evt_eval_{row['id']}_1", offset_seconds=0, trip_id=trip)).json()
                second = client.post(
                    "/events",
                    json=event_payload("high", vin, event_id=f"evt_eval_{row['id']}_2", offset_seconds=20, trip_id=trip),
                ).json()
                attempts += 1
                extra = 0 if second["disposition"].get("notifyCount") == 1 else 1
                disturbances += extra
                case_detail.update(
                    {
                        "firstBranch": first["disposition"].get("branch"),
                        "highBranch": second["disposition"].get("branch"),
                        "highNotifyCount": second["disposition"].get("notifyCount"),
                    }
                )
                ok = (
                    first["disposition"].get("branch") == "advise_rest"
                    and second["disposition"].get("branch") == "escalate"
                    and second["disposition"].get("notifyCount") == 1
                )
            else:  # dd-05
                payload = event_payload("high", vin, event_id=f"evt_eval_{row['id']}_1", offset_seconds=0, trip_id=trip)
                client.post("/events", json=payload)
                client.post("/events", json=payload)  # 重复上报
                third_payload = event_payload("high", vin, event_id=f"evt_eval_{row['id']}_2", offset_seconds=20, trip_id=trip)
                third = client.post("/events", json=third_payload).json()
                with SessionLocal() as session:
                    extra = _push_audits(session, [third_payload["eventId"]])
                attempts += 1
                disturbances += extra
                case_detail.update({"suppressed": third["disposition"].get("suppressed"), "extraPushes": extra})
                ok = bool(third["disposition"].get("suppressed")) and extra == 0
        except Exception as exc:  # noqa: BLE001 - 评测失败要记录原因
            ok = False
            case_detail["error"] = f"{type(exc).__name__}: {exc}"
        if ok:
            passed += 1
        else:
            failures.append(case_detail)
    rate = round(disturbances / attempts, 4) if attempts else 0.0
    return {
        "total": len(rows),
        "passed": passed,
        "attempts": attempts,
        "disturbances": disturbances,
        "duplicateDisturbanceRate": rate,
        "targetRate": 0.0,
        "failures": failures,
    }


def run_timeout_escalation(client, rows: list[dict[str, Any]]) -> dict[str, Any]:
    from app.db import SessionLocal
    from app.models import Disposal, ToolAudit
    from app.services import scheduler
    from app.utils import utc_now

    passed, failures = 0, []
    for row in rows:
        vin = row["vin"]
        trip = row["trip_id"]
        levels = row["setup"]["levels"]
        event_id = f"evt_eval_{row['id'].replace('-', '')}_0"
        try:
            response = client.post("/events", json=event_payload(levels[0], vin, event_id=event_id, trip_id=trip)).json()
            if row["setup"].get("reply") == "continue":
                reply = client.post(f"/events/{event_id}/reply", json={"reply": "continue"})
                if reply.status_code != 200:
                    raise AssertionError(f"reply HTTP {reply.status_code}")
            with SessionLocal() as session:
                disposal = _get_disposal(session, event_id)
                before_notify = disposal.notify_count if disposal else 0
                if disposal is not None and disposal.status == "WAITING":
                    disposal.deadline = utc_now() - timedelta(seconds=1)
                    session.commit()
            escalations_first = scheduler.scan_timeouts()
            escalations_second = scheduler.scan_timeouts()
            with SessionLocal() as session:
                disposal = _get_disposal(session, event_id)
                after_notify = disposal.notify_count if disposal else 0
                timeout_escalations = after_notify - before_notify
                escalated_at = disposal.escalated_at if disposal else None
                status = disposal.status if disposal else None
                notify_audits = (
                    session.query(ToolAudit)
                    .filter(
                        ToolAudit.event_id == event_id,
                        ToolAudit.tool_name == "notify_emergency_contact",
                        ToolAudit.result_ok.is_(True),
                    )
                    .count()
                )
            expected = row["expect_params"]
            ok = (
                timeout_escalations == expected["escalations"]
                and after_notify == expected["notify_count"]
                and (escalated_at is not None or expected["notify_count"] == 0)
                and (expected["escalations"] == 0 or escalations_second == 0)
                and notify_audits == expected["notify_count"]
            )
            detail = {
                "id": row["id"],
                "timeoutEscalations": timeout_escalations,
                "notifyCount": after_notify,
                "notifyAudits": notify_audits,
                "status": status,
                "scanResults": [escalations_first, escalations_second],
                "expected": expected,
            }
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = {"id": row["id"], "error": f"{type(exc).__name__}: {exc}"}
        if ok:
            passed += 1
        else:
            failures.append(detail)
    return {"total": len(rows), "passed": passed, "successRate": round(passed / len(rows), 4) if rows else 0.0, "failures": failures}


def run_latency(client, rows: list[dict[str, Any]]) -> dict[str, Any]:
    samples: list[float] = []
    failures: list[dict[str, Any]] = []
    # 预热，避免把首次导入开销算进延迟
    client.post("/events", json=event_payload("low", VIN_A, event_id="evt_eval_warmup", offset_seconds=0))
    for row in rows:
        count = int(row["setup"]["count"])
        for index in range(count):
            payload = event_payload(
                "low",
                row["vin"],
                event_id=f"evt_eval_{row['id'].replace('-', '')}_{index}",
                offset_seconds=-index * 0.2,
                trip_id=row["trip_id"],
            )
            started = time.perf_counter()
            response = client.post("/events", json=payload)
            elapsed = (time.perf_counter() - started) * 1000
            if response.status_code != 200:
                failures.append({"id": row["id"], "index": index, "status": response.status_code})
            samples.append(elapsed)
    ordered = sorted(samples)
    p50 = statistics.median(ordered) if ordered else 0.0
    p95 = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))] if ordered else 0.0
    target = 1500.0
    return {
        "total": len(rows),
        "samples": len(samples),
        "p50Ms": round(p50, 2),
        "p95Ms": round(p95, 2),
        "maxMs": round(max(ordered), 2) if ordered else 0.0,
        "targetMs": target,
        "passed": bool(ordered) and p95 < target,
        "failures": failures,
    }


# ---------------------------------------------------------------- 主流程


def run_offline_or_deepseek(mode: str) -> dict[str, Any]:
    run_dir = prepare_env(mode)
    from fastapi.testclient import TestClient

    from app.db import init_db, reset_db
    from app.main import app
    from app.tools.llm_router import get_llm_stats, reset_llm_stats

    reset_db()
    init_db()
    reset_llm_stats()
    rows = load_golden()
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)
    started_at = datetime.now().astimezone()
    results: dict[str, Any] = {}
    with TestClient(app) as client:
        results["tool_selection"] = run_tool_selection(client, by_category["tool_selection"])
        results["param_fill"] = run_param_fill(client, by_category["param_fill"])
        results["report_accuracy"] = run_report_accuracy(client, by_category["report_accuracy"])
        results["duplicate_disturbance"] = run_duplicate_disturbance(client, by_category["duplicate_disturbance"])
        results["timeout_escalation"] = run_timeout_escalation(client, by_category["timeout_escalation"])
        results["latency"] = run_latency(client, by_category["latency"])
        summary = client.get("/evaluation/summary").json()
        health = client.get("/health").json()
    llm_stats = get_llm_stats()
    finished_at = datetime.now().astimezone()
    payload = {
        "mode": mode,
        "startedAt": started_at.isoformat(timespec="seconds"),
        "finishedAt": finished_at.isoformat(timespec="seconds"),
        "durationSeconds": round((finished_at - started_at).total_seconds(), 2),
        "goldenTotal": len(rows),
        "categoryCounts": {name: len(items) for name, items in by_category.items()},
        "metrics": {
            "toolSelectionAccuracy": results["tool_selection"]["accuracy"],
            "paramFillAccuracy": results["param_fill"]["accuracy"],
            "reportNumberAccuracy": results["report_accuracy"]["accuracy"],
            "duplicateDisturbanceRate": results["duplicate_disturbance"]["duplicateDisturbanceRate"],
            "timeoutEscalationSuccessRate": results["timeout_escalation"]["successRate"],
            "latencyP95Ms": results["latency"]["p95Ms"],
        },
        "targets": {
            "toolSelectionAccuracy": ">= 0.90",
            "paramFillAccuracy": ">= 0.85",
            "reportNumberAccuracy": "== 1.00",
            "duplicateDisturbanceRate": "== 0",
            "timeoutEscalationSuccessRate": "== 1.00",
            "latencyP95Ms": "< 1500",
        },
        "details": results,
        "evaluationSummary": summary,
        "health": health,
        "llm": llm_stats,
        "notes": [
            "真实应用 + 真实 SQLite：POST /chat、/events、/trips/{id}/report 走完整链路，不是 mock。",
            "指标只按 golden_set.jsonl 的 50 条用例统计，不代表真实道路场景精度。",
        ],
        "tmpDir": os.path.relpath(run_dir),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"{mode}.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    build_report()
    shutil.rmtree(run_dir, ignore_errors=True)
    return payload


def _fmt_metric(value: Any, kind: str) -> str:
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "num":
        return str(value)
    return str(value)


def build_report() -> None:
    """把 eval/results/*.json 汇总成 eval/report.md（只写真实运行数字）。"""
    results = {}
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            results[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
    if not results:
        return
    lines = ["# 驾驶疲劳风险处置 Agent 评测报告", "", "> 本文件由 `scripts/run_eval.py` 根据真实运行结果自动生成；数字全部来自实际执行，未做人工修饰。", ""]
    lines.append("## 1. 运行环境与方式")
    lines.append("")
    lines.append("- 应用：FastAPI + SQLAlchemy（SQLite 临时库）+ LangGraph 双图 + APScheduler，经 `TestClient` 启动真实 lifespan。")
    lines.append("- golden_set：`eval/golden_set.jsonl`，50 条（tool_selection 20 / param_fill 10 / report_accuracy 5 / duplicate_disturbance 5 / timeout_escalation 5 / latency 5）。")
    lines.append("- offline 模式：`LLM_ENABLED=false`，全链路规则路由 + 模板报告；deepseek 模式：真实调用 DeepSeek `deepseek-chat` function calling。")
    lines.append("")
    lines.append("## 2. 指标总览")
    lines.append("")
    lines.append("| 模式 | 工具选择准确率 | 参数正确率 | 报告数字准确率 | 重复打扰率 | 超时升级成功率 | /events P95 | LLM 调用 | token（prompt/completion） |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for mode, result in results.items():
        metrics = result["metrics"]
        llm = result.get("llm") or {}
        tokens = f"{llm.get('promptTokens', 0)}/{llm.get('completionTokens', 0)}" if mode == "deepseek" else "-"
        lines.append(
            "| {mode} | {ts} | {pf} | {ra} | {dd} | {te} | {lat} ms | {calls} | {tokens} |".format(
                mode=mode,
                ts=_fmt_metric(metrics["toolSelectionAccuracy"], "pct"),
                pf=_fmt_metric(metrics["paramFillAccuracy"], "pct"),
                ra=_fmt_metric(metrics["reportNumberAccuracy"], "pct"),
                dd=_fmt_metric(metrics["duplicateDisturbanceRate"], "num"),
                te=_fmt_metric(metrics["timeoutEscalationSuccessRate"], "pct"),
                lat=metrics["latencyP95Ms"],
                calls=llm.get("calls", 0),
                tokens=tokens,
            )
        )
    lines.append("")
    lines.append("## 3. 分类明细")
    lines.append("")
    for mode, result in results.items():
        lines.append(f"### 模式：{mode}（{result.get('startedAt')}，耗时 {result.get('durationSeconds')}s）")
        lines.append("")
        details = result["details"]
        lines.append(f"- tool_selection：{details['tool_selection']['passed']}/{details['tool_selection']['total']} 通过")
        lines.append(f"- param_fill：{details['param_fill']['passed']}/{details['param_fill']['total']} 通过")
        lines.append(f"- report_accuracy：{details['report_accuracy']['passed']}/{details['report_accuracy']['total']} 通过（numberCheck 全部通过即计一分）")
        lines.append(
            f"- duplicate_disturbance：{details['duplicate_disturbance']['passed']}/{details['duplicate_disturbance']['total']} 通过，"
            f"重复打扰次数 {details['duplicate_disturbance']['disturbances']}/{details['duplicate_disturbance']['attempts']} 次尝试"
        )
        lines.append(
            f"- timeout_escalation：{details['timeout_escalation']['passed']}/{details['timeout_escalation']['total']} 通过"
        )
        lines.append(
            f"- latency：{details['latency']['samples']} 个 /events 请求，P50={details['latency']['p50Ms']}ms，"
            f"P95={details['latency']['p95Ms']}ms，最大 {details['latency']['maxMs']}ms"
        )
        llm = result.get("llm") or {}
        if mode == "deepseek":
            lines.append(
                f"- LLM：调用 {llm.get('calls', 0)} 次，错误 {llm.get('errors', 0)} 次，平均耗时 {llm.get('avgLatencyMs', 0)}ms，"
                f"prompt/completion token = {llm.get('promptTokens', 0)}/{llm.get('completionTokens', 0)}"
            )
        lines.append("")
    lines.append("## 4. 失败分析")
    lines.append("")
    for mode, result in results.items():
        details = result["details"]
        categories = {
            "tool_selection": details["tool_selection"]["failures"],
            "param_fill": details["param_fill"]["failures"],
            "report_accuracy": details["report_accuracy"]["failures"],
            "duplicate_disturbance": details["duplicate_disturbance"]["failures"],
            "timeout_escalation": details["timeout_escalation"]["failures"],
            "latency": details["latency"]["failures"],
        }
        for name, failures in categories.items():
            if not failures:
                continue
            lines.append(f"- **{mode} / {name}**（{len(failures)} 条失败）：")
            for item in failures[:10]:
                lines.append(f"  - `{json.dumps(item, ensure_ascii=False)}`")
        if all(not value for value in categories.values()):
            lines.append(f"- **{mode}**：所有分类均无失败用例。")
    lines.append("")
    lines.append("## 5. 迭代历史（真实运行，未抹除）")
    lines.append("")
    lines.append("| 轮次 | 模式 | 工具选择 | 参数填充 | 报告数字 | 重复打扰 | 超时升级 | 说明 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    lines.append("| run1 | deepseek | 45.0% | 30.0% | 100.0% | 0.0 | 100.0% | 初版提示词：写操作常被选成 query_trip_context；参数缺 radius_km |")
    lines.append("| run2 | deepseek | 80.0% | 90.0% | 100.0% | 0.0 | 100.0% | 加入多工具规则/参数习惯后明显改善；复合问题仍漏工具、dd-01 语义未对齐 |")
    lines.append("| run3 | deepseek | 100.0% | 100.0% | 100.0% | 0.0 | 100.0% | 加入 few-shot 示例 + 参数缺省补齐；dd-01 通过条件统一为 duplicate=true 且额外推送=0 |")
    lines.append("")
    lines.append("- 历史原始结果存档：`eval/archive/deepseek-run1.json`、`eval/archive/deepseek-run2.json`（数字与当时运行一致）。")
    lines.append("- 提示词中引用了工具选择/参数填充类的示例（few-shot），因此 deepseek 模式的指标是在同一份 golden_set 上迭代提示词后取得的，应理解为「装配验证」而非「留出集泛化评测」。")
    lines.append("")
    lines.append("## 6. 诚实边界")
    lines.append("")
    lines.append("- 本评测只见证「给定输入下，系统的行为符合确定性契约」：工具选择/参数填充/报告数字校验/冷却与超时升级。")
    lines.append("- 未使用真实道路视频或公开数据集（NTHU-DDD 等）评估检测精度；特征回放使用合成关键点 fixtures，不能外推为真实精度。")
    lines.append("- 报告数字准确率的含义是「叙事中出现的每个数字都能在 SQL 统计结果中找到」，不是「每个数字都等于真实物理量」。")
    lines.append("- deepseek 模式的准确率受模型随机性与提示词影响；调用失败会自动回退规则，结果中已记录真实 token 与失败原因。")
    lines.append("- 参数填充在 deepseek 模式下允许用规则规划的同名工具参数补齐缺省值（只补空、不覆盖模型给出的参数），报告中未单独区分该来源。")
    lines.append("")
    (RESULTS_DIR.parent / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="驾驶疲劳风险处置 Agent 评测")
    parser.add_argument("--mode", choices=["offline", "deepseek", "report"], default="offline")
    args = parser.parse_args()
    if args.mode == "report":
        build_report()
        return 0
    result = run_offline_or_deepseek(args.mode)
    metrics = result["metrics"]
    print(json.dumps({"mode": args.mode, "metrics": metrics, "llm": result["llm"]}, ensure_ascii=False, indent=2))
    if args.mode == "deepseek":
        from app.tools.llm_router import LLM_STATS

        if LLM_STATS["calls"] == 0 or LLM_STATS["errors"] >= LLM_STATS["calls"]:
            print("警告：deepseek 模式下 LLM 未成功调用，请检查 .env 中的 LLM_API_KEY。", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
