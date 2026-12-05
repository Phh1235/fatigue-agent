"""命令行演示：四个合成/回放场景逐帧特征 -> 规则引擎判级。

默认离线运行（不依赖 LLM、不启动服务）：
    python scripts/demo_replay.py --scenario blink --stride 30

可选把回放帧按固定步长投递到运行中的服务（需先 start.ps1 启动 8001 端口）：
    python scripts/demo_replay.py --scenario head_down --post-url http://127.0.0.1:8001
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from app.risk.rules_engine import get_rules_engine  # noqa: E402
from app.utils import iso_local, utc_now  # noqa: E402
from app.vision.extractor import SCENARIOS, extract_frames, summarize_frames  # noqa: E402

DEFAULT_CONTEXT = {
    "speedKph": 100,
    "continuousDriveMin": 150,
    "localTime": "14:30",
    "roadType": "highway",
    "weather": "clear",
}

DEFAULT_VIN = "LSVFA49J8N2123456"


def _format_frame(frame, decision) -> str:
    pose = frame.headPose or {"pitch": 0.0}
    return (
        f"{frame.timestampMs:>6}ms  EAR={frame.ear:.3f}  MAR={frame.mar:.3f}  "
        f"PERCLOS30s={frame.perclos30s:.3f}  PERCLOS60s={frame.perclos60s:.3f}  "
        f"closed={frame.closedDurationMs:>4}ms  yawn={frame.yawnCount60s}  "
        f"pitch={pose['pitch']:>6.1f}  ->  {decision.risk_level}({decision.risk_score})"
    )


def run_scenario(scenario: str, limit: int, stride: int, context: dict, fixture_dir: str | None) -> dict:
    engine = get_rules_engine()
    frames = extract_frames(scenario, limit=limit, fixture_dir=fixture_dir)
    summary = summarize_frames(frames)
    print(f"\n=== 场景 {scenario} （{len(frames)} 帧 / {summary.get('durationMs')} ms）===")
    print(f"    fixture: data/fixtures/{scenario}.npz")
    for index, frame in enumerate(frames):
        if index % max(stride, 1) != 0:
            continue
        payload = frame.to_features_payload()
        decision = engine.evaluate(payload, context)
        print(_format_frame(frame, decision))
    peak = max(frames, key=lambda frame: frame.closedDurationMs) if frames else None
    peak_decision = engine.evaluate(peak.to_features_payload(), context) if peak is not None else None
    print(
        "   汇总: maxPerclos30s=%.4f maxClosedDurationMs=%s maxYawnCount60s=%s maxPitch=%s faces=%s"
        % (
            summary.get("maxPerclos30s"),
            summary.get("maxClosedDurationMs"),
            summary.get("maxYawnCount60s"),
            summary.get("maxPitch"),
            summary.get("faces"),
        )
    )
    if peak_decision is not None:
        print(f"   最长闭眼帧判级: {peak_decision.risk_level} / {peak_decision.risk_score}（reasons: {'；'.join(peak_decision.reasons)}）")
    return {"scenario": scenario, "summary": summary, "frames": frames, "context": context}


def push_events(scenario: str, frames: list, stride: int, context: dict, post_url: str, vin: str) -> None:
    base_url = post_url.rstrip("/")
    start = utc_now()
    sent = 0
    print(f"\n--- 向 {base_url}/events 投递场景 {scenario}（每 {stride} 帧一条，共 {len(range(0, len(frames), max(stride, 1)))} 条）---")
    with httpx.Client(base_url=base_url, timeout=15.0) as client:
        health = client.get("/health")
        print(f"    /health -> {health.status_code} {health.json().get('status')}")
        for index in range(0, len(frames), max(stride, 1)):
            frame = frames[index]
            ts = start + timedelta(seconds=index // 15)  # 场景按 15fps 计，避免同一秒时间戳冲突
            payload = {
                "eventId": f"evt-demo-{scenario}-{frame.timestamp_ms}",
                "vin": vin,
                "timestamp": iso_local(ts),
                "features": frame.to_features_payload(),
                "context": context,
            }
            response = client.post("/events", json=payload)
            body = response.json()
            if response.status_code == 200:
                disposition = body.get("disposition", {})
                print(
                    f"    #{index:>3} -> {body.get('riskLevel')}({body.get('riskScore')}) "
                    f"branch={disposition.get('branch')} status={disposition.get('status')} "
                    f"dup={body.get('duplicate')} late={body.get('late')}"
                )
            else:
                print(f"    #{index:>3} -> HTTP {response.status_code} {body.get('error', body)}")
            sent += 1
    print(f"   已投递 {sent} 条事件")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="驾驶疲劳风险处置 Agent 场景回放演示")
    parser.add_argument("--scenario", default="all", choices=(*SCENARIOS, "all"))
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--stride", type=int, default=30)
    parser.add_argument("--fixture-dir", default=None)
    parser.add_argument("--context", default=None, help="JSON 字符串，覆盖默认上下文")
    parser.add_argument("--post-url", default=None, help="运行中的服务地址，如 http://127.0.0.1:8001")
    parser.add_argument("--vin", default=DEFAULT_VIN)
    args = parser.parse_args(argv)

    context = dict(DEFAULT_CONTEXT)
    if args.context:
        context.update(json.loads(args.context))
    print(f"上下文: {json.dumps(context, ensure_ascii=False)}")

    scenarios = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    results = []
    for scenario in scenarios:
        results.append(run_scenario(scenario, args.limit, args.stride, context, args.fixture_dir))

    if args.post_url:
        for item in results:
            push_events(item["scenario"], item["frames"], args.stride, context, args.post_url, args.vin)
    else:
        print("\n提示: 加 --post-url http://127.0.0.1:8001 可把回放帧投递到运行中的服务，观察判级与处置分支。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
