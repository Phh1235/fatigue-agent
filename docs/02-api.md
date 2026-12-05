# 02 · API 接口文档（驾驶疲劳风险处置 Agent）

服务地址：`http://127.0.0.1:8001`，OpenAPI 文档：`GET /docs`。
所有响应均为 JSON；时间戳统一为带时区的 ISO-8601 字符串（服务默认使用 `Asia/Shanghai` 本地时区偏移，例如 `2026-12-05T09:20:00+08:00`）。

## 1. 错误响应格式

所有业务错误统一为：

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "请求参数校验失败",
    "details": [{"field": "body.timestamp", "message": "Field required", "type": "missing"}]
  }
}
```

| HTTP | code | 触发场景 |
| --- | --- | --- |
| 400 | `BAD_REQUEST` / `TOOL_VALIDATION_ERROR` / `TOOL_ERROR` | 请求语义错误、工具参数不合法、工具执行失败 |
| 403 | `TOOL_FORBIDDEN` | 工具在当前处置分支无调用权限 |
| 404 | `NOT_FOUND` | 事件/行程报告/工具不存在 |
| 409 | `CONFLICT` | 对已结束或不可回复的处置回复（如 SUPPRESSED 事件） |
| 422 | `VALIDATION_ERROR` | Pydantic 严格校验失败（details 仅保留脱敏后的字段级信息） |
| 503 | `LLM_ERROR` | LLM 调用失败且无法回退 |

## 2. 健康检查

### GET /health

```json
{
  "status": "ok",
  "db": "ok",
  "llm": "deepseek",
  "version": "1.0.0",
  "eventBus": "memory",
  "scheduler": {
    "enabled": true,
    "running": true,
    "timeoutScanSeconds": 5.0,
    "lateCompensationSeconds": 30.0,
    "stats": {"timeoutScans": 0, "escalations": 0, "lateCompensated": 0}
  },
  "tools": 8,
  "latePending": 0
}
```

`llm` 取值：`offline`（未启用 LLM 或未配置 key）/ `deepseek`（已启用且配置了 key）。

## 3. 事件上报

### POST /events

请求体（`extra="forbid"`，字段多传会 422）：

```json
{
  "eventId": "evt-20261205-0001",
  "vin": "LSVFA49J8N2123456",
  "tripId": "T20261205001",
  "timestamp": "2026-12-05T09:20:00+08:00",
  "features": {
    "ear": 0.11, "earLeft": 0.10, "earRight": 0.12,
    "mar": 0.22, "perclos30s": 0.62, "perclos60s": 0.36,
    "closedDurationMs": 4200, "yawnCount60s": 1,
    "headPose": {"pitch": 6.5, "yaw": 1.2, "roll": -0.8},
    "gazeOffset": 0.12
  },
  "context": {
    "speedKph": 100, "continuousDriveMin": 150,
    "localTime": "09:20", "roadType": "highway", "weather": "clear"
  }
}
```

响应 `200 OK`：

```json
{
  "eventId": "evt-20261205-0001",
  "tripId": "T20261205001",
  "riskLevel": "high",
  "riskScore": 90,
  "reasons": ["PERCLOS30s=0.620 ≥ 高危阈值 0.425", "连续闭眼 4200ms ≥ 高危阈值 3000ms"],
  "disposition": {"branch": "escalate", "status": "WAITING", "alerted": true,
                  "deadline": "2026-12-05T09:20:30+08:00", "escalatedAt": "...", "notifyCount": 1},
  "duplicate": false,
  "late": false
}
```

说明：

- **幂等**：同 `eventId` 或同 `(vin, timestamp)` 重复上报返回首次结果，`duplicate=true`，HTTP 仍为 200，不再重复推送/落库。
- **迟到**：`now - timestamp > 60s` 视为迟到事件，仍然落库并判级，但处置状态记为 `LATE_PENDING`（`suppressed=true`），由后台补偿任务处理，不在实时链路推送；响应 `late=true`。
- **tripId**：不传时服务端按 `T{yyyymmdd}{序号}` 生成；同车 2 小时内的事件会沿用最近一次行程号。
- 判级结果完全由 `config/risk_rules.yaml` 决策表解释，`reasons` 中每个阈值/倍数均可追溯到当次特征或上下文。

### GET /events/{eventId}

返回单个事件及其当前处置状态（404 表示不存在）。

### GET /events?vin=&trip_id=&limit=

按车辆/行程过滤事件列表，`limit` 默认 20、最大 200；响应 `{"count": n, "events": [...]}`。

### GET /trips/{tripId}/events

返回该行程下全部事件：`{"tripId": ..., "vin": ..., "count": n, "events": [...]}`。

## 4. 处置回复

### POST /events/{eventId}/reply

```json
{"reply": "resting"}
```

`reply` 仅允许 `resting` / `continue`：

- `resting`：司机确认已休息，处置状态置为 `CLOSED`，取消超时定时；
- `continue`：司机关闭弹窗但继续驾驶，保持 `WAITING`，等待超时任务升级。

```json
{"eventId": "evt-20261205-0001", "reply": "resting", "status": "CLOSED", "deadline": null}
```

对 `SUPPRESSED`/`LATE_PENDING`/`SILENT` 事件回复会返回 409 `CONFLICT`。

## 5. 特征回放

### GET /features/replay?scenario=normal|blink|yawn|head_down&limit=300&calibrate=true

读取 `data/fixtures/*.npz` 关键点序列，逐帧运行特征提取器，返回：

```json
{
  "scenario": "blink",
  "frames": [{"timestampMs": 0, "ear": 0.301, "earLeft": 0.30, "earRight": 0.30,
              "mar": 0.201, "perclos30s": 0.0, "perclos60s": 0.0,
              "closedDurationMs": 0, "yawnCount60s": 0, "earThreshold": 0.165,
              "headPose": {"pitch": 0.4, "yaw": 0.1, "roll": 0.0},
              "gazeOffset": 0.0, "distraction": false, "dropped": false, "faceIou": 1.0}],
  "summary": {"faces": 300, "durationMs": 19933, "maxPerclos30s": 0.2549,
              "maxClosedDurationMs": 800, "maxYawnCount60s": 0, "maxMar": 0.2012,
              "maxPitch": 1.62}
}
```

`limit` 取值 1–1000；fixture 缺失时回退到合成关键点生成器（不依赖任何外部视频/模型）。

## 6. 行程报告

### POST /trips/{tripId}/report

基于 SQL 统计生成报告：先由 `report_service` 统计结构化数据，再生成叙事（LLM 可用时），并执行**数字校验**——叙事中的每个数字必须能在统计值集合中找到（含百分比/分钟等格式变体），失败最多重写 2 次，仍失败回退模板。返回：

```json
{
  "reportId": "RPT_T20261205001",
  "tripId": "T20261205001",
  "narrative": "...",
  "stats": {"eventCount": 3, "byRisk": {"high": 1, "medium": 2, "low": 0}, "maxPerclos30s": 0.62, "...": "..."},
  "numberCheck": {"passed": true, "violations": [], "rewrites": 0,
                  "fallback": false, "narrativeSource": "template", "reportVersion": "1.0"},
  "evidence": {"eventIds": ["..."], "highRiskEvents": ["..."], "source": "events / disposals 表 SQL 统计（非模型生成）"}
}
```

### GET /trips/{tripId}/report

读取最近一次生成的报告；未生成返回 404。

## 7. 对话问答

### POST /chat

```json
{"message": "这趟当前风险怎么样？", "vin": "LSVFA49J8N2123456", "tripId": "T20261205001", "sessionId": "s-1"}
```

字段使用 camelCase（`tripId`/`sessionId`），传入 `trip_id` 会因 `extra="forbid"` 返回 422。

响应：

```json
{
  "reply": "根据工具数据：...",
  "intent": "data",
  "intentMethod": "rule",
  "planMethod": "rule",
  "toolCalls": [{"name": "query_trip_context", "ok": true, "params": {"vin": "..."}, "auditId": 1}],
  "sources": [],
  "sessionId": "s-1",
  "usedLlm": false,
  "latencyMs": 12.3,
  "llmStats": {"calls": 0, "mode": "offline"}
}
```

路由规则（硬路由）：

- **实时数据问题**（我的/当前/这趟/最近/刚才/服务区在哪…）→ 必须走工具，禁止用知识库回答数据；
- **知识问题**（为什么/怎么办/规定/建议…）→ 走 BM25 知识库，回答附「来源：{title}」，无命中时如实说明未收录；
- **混合问题** → 先工具取数、再补充知识；写操作（提醒/通知/生成报告）→ 调写工具。
- 无 key（`.env` 默认 `LLM_ENABLED=false`）时全部走确定性规则与模板，可离线运行。

## 8. 工具

### GET /tools

返回 `{"count": 8, "tools": [{"name", "description", "usage", "notUsage", "readOnly", "idempotent", "allowedBranches", "requires", "paramsSchema"}]}`。

### POST /tools/{toolName}/invoke

演示/联调用的直接调用入口；业务主链路仍由 LangGraph 状态机驱动。

```json
{"params": {"vin": "LSVFA49J8N2123456", "radius_km": 30, "facilities": ["加油"]}, "branch": "advise_rest", "eventId": null}
```

- 成功：`{"ok": true, "data": {...}, "idempotentReuse": false, "auditId": 12, "tool": "..."}`；
- 分支权限越界：403 `TOOL_FORBIDDEN`（例如 `notify_emergency_contact` 只允许 escalate 分支）；
- 参数不合法：400 `TOOL_VALIDATION_ERROR`；工具不存在：404；
- 写工具幂等：相同工具 + 相同参数摘要 + 相同 eventId 的重复调用返回首次结果并标记 `idempotentReuse=true`。

### GET /tools/audit/count?tool_name=

返回工具审计数量（可选按工具名过滤）。

## 9. 评测与演示

### GET /evaluation/summary

返回当前库内的评测汇总：`events / byRisk / disposals / byBranch / lateEvents / latePending / toolCalls / toolCounts / llm / scheduler / bus / knowledge`。

### GET /demo

返回单文件 HTML 演示页（内联 CSS/JS、无 CDN）：4 场景回放曲线 → 判级 → 注入高危事件 → 展示处置分支与倒计时 → 生成报告 → 聊天问答。

### GET /

根路径返回服务名、版本、演示地址、健康检查与文档地址。
