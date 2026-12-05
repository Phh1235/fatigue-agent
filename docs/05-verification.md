# 05 · 验证记录（命令与真实输出）

> 本文所有输出均来自本机真实执行（Windows 11 + PowerShell 5.1/7、Python 3.12.14）。
> 为便于阅读，长输出做了截断，只保留关键字段；完整原始结果见 `eval/results/*.json`。

## 1. 环境与依赖

```powershell
# 基础 Python 解释器
& "D:\Miscellaneous\DSH\项目\_scratch\uv-python\cpython-3.12.14-windows-x86_64-none\python.exe" -m venv .venv
# 本机中文路径下 venv 自带的 ensurepip 失败，改用 uv 建 venv 并安装依赖：
& "D:\biancheng\uv\.local\bin\uv.exe" venv --allow-existing .venv --python "<基础解释器>"
& "D:\biancheng\uv\.local\bin\uv.exe" pip install --python .\.venv\Scripts\python.exe `
    -r requirements.txt --index-url https://mirrors.aliyun.com/pypi/simple/
```

结果：主依赖全部安装成功（fastapi / uvicorn / pydantic / pydantic-settings / httpx / numpy /
pyyaml / sqlalchemy / apscheduler / redis / python-dateutil / langgraph / opencv-python-headless 5.1.0 /
pytest / pytest-asyncio），导入探测通过：

```text
imports ok
cv2 5.1.0
```

可选视觉依赖 `mediapipe` **未安装**（`ModuleNotFoundError: No module named 'mediapipe'`），
因此真实视频链路未实测；回放/合成链路不依赖它，可以独立运行（见 docs/03 第 10 节）。

## 2. 单元测试

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
```

最终结果：

```text
........................................................................ [ 53%]
..............................................................           [100%]
134 passed in 5.58s
```

覆盖：特征公式手算（EAR/MAR 索引与公式、PERCLOS 时间窗、closedDuration、OneEuro、IoU、头姿）、
4 个合成场景、YAML 判级边界与上下文修正、事件严格校验/幂等/迟到、处置三分支与越权、
回复与超时只升级一次、冷却、报告数字拦截与回退、RAG 路由、工具幂等审计、API 全端点。

## 3. Fixtures 生成与场景回放

```powershell
& ".\.venv\Scripts\python.exe" scripts\gen_fixtures.py
& ".\.venv\Scripts\python.exe" scripts\demo_replay.py --scenario all --stride 100
```

生成 `data/fixtures/{normal,blink,yawn,head_down}.npz`（约 1.0MB/个，确定性、无外部数据）。
`/features/replay` 实测（300 帧、20s）：

| 场景 | maxPerclos30s | maxClosedDurationMs | maxYawnCount60s | maxPitch | 判级/备注 |
| --- | --- | --- | --- | --- | --- |
| normal | 0.0 | 134 | 0 | 1.65° | 无疲劳事件 |
| blink | 0.2549 | 800 | 0 | 1.62° | 中风险（PERCLOS 超中危阈值） |
| yawn | 0 | 0 | 3 | 11.64° | 中风险（哈欠次数） |
| head_down | 0 | 0 | 0 | 31.13° | distraction=true，不单独升疲劳高危 |

## 4. 评测

```powershell
# 离线模式（无需 API key，可复现）
& ".\.venv\Scripts\python.exe" scripts\run_eval.py --mode offline

# 真实 DeepSeek function calling
$env:LLM_ENABLED="true"
& ".\.venv\Scripts\python.exe" scripts\run_eval.py --mode deepseek
```

真实输出（截取 metrics / llm）：

```json
{"mode": "offline",
 "metrics": {"toolSelectionAccuracy": 1.0, "paramFillAccuracy": 1.0,
             "reportNumberAccuracy": 1.0, "duplicateDisturbanceRate": 0.0,
             "timeoutEscalationSuccessRate": 1.0, "latencyP95Ms": 10.27},
 "llm": {"calls": 0, "mode": "offline"}}

{"mode": "deepseek",
 "metrics": {"toolSelectionAccuracy": 1.0, "paramFillAccuracy": 1.0,
             "reportNumberAccuracy": 1.0, "duplicateDisturbanceRate": 0.0,
             "timeoutEscalationSuccessRate": 1.0, "latencyP95Ms": 11.31},
 "llm": {"calls": 102, "errors": 0, "promptTokens": 86183, "completionTokens": 8609,
         "totalLatencyMs": 80712.3, "avgLatencyMs": 791.3, "mode": "deepseek"}}
```

迭代历史（含失败分析）与诚实边界见 `eval/report.md`（自动生成）与 docs/04-eval.md。
真实失败记录保留在 `eval/archive/deepseek-run1.json`（45%/30%）与 `deepseek-run2.json`（80%/90%）。

## 5. uvicorn 真实进程验证

```powershell
& ".\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

（后台 job 启动，验证完 kill；数据库为全新 SQLite。）

抓取到的真实响应（节选）：

```text
GET /health -> 200 | {"status": "ok", "db": "ok", "llm": "deepseek", "version": "1.0.0",
  "eventBus": "memory", "scheduler": {"enabled": true, "running": true,
  "timeoutScanSeconds": 5.0, "lateCompensationSeconds": 30.0, ...}, "tools": 8, "latePending": 0}
GET /demo -> 200 | html 19361 chars, has-inject=True
GET /features/replay blink -> 200 | {"frames": 300, "durationMs": 19933, "maxPerclos30s": 0.2549,
  "maxClosedDurationMs": 800, "maxYawnCount60s": 0, "maxMar": 0.2045, "maxPitch": 1.62}
POST /events high -> 200 | {"eventId": "evt-verify-final-001", "tripId": "T20261205001",
  "riskLevel": "high", "riskScore": 90, "duplicate": false, "late": false}
POST /events duplicate -> 200 | {"duplicate": true, "eventId": "evt-verify-final-001"}
GET /events?vin= -> 200 | count=1
GET /trips/T20261205001/events -> 200 | count=1
POST /events/{id}/reply resting -> 200 | {"eventId": "evt-verify-final-001", "reply": "resting",
  "status": "CLOSED", "deadline": null}
POST /chat knowledge -> 200 | {"intent": "knowledge",
  "sources": ["20 分钟小睡为什么有效", "凌晨行车的特殊风险", "夜间驾驶的疲劳风险"], "usedLlm": true}
POST /chat data -> 200 | {"intent": "data", "toolCalls": ["query_trip_context"], "planMethod": "llm"}
POST /trips/{id}/report -> 200 | {"numberCheck": {"passed": true, "violations": [],
  "rewrites": 1, "fallback": false, "narrativeSource": "llm", "checkedNumbers": 13},
  "evidenceIds": 1, "eventCount": 1}
GET /evaluation/summary -> 200 | {"events": 1, "byRisk": {"high": 1, "medium": 0, "low": 0},
  "disposals": 1, "byBranch": {"silent": 0, "advise_rest": 0, "escalate": 1},
  "toolCalls": 4, "llm": {"calls": 7, "errors": 0}, "bus": {"mode": "memory", "ok": true},
  "knowledge": 32}
```

异常/边界路径（同一进程）也实测通过：

```text
POST /tools/notify_emergency_contact/invoke  branch=advise_rest -> 403
  {"error": {"code": "TOOL_FORBIDDEN",
   "message": "工具 notify_emergency_contact 不允许在处置分支 advise_rest 调用（允许：escalate 或对话直接调用）"}}
POST /tools/send_voice_alert/invoke  params={"vin": "..."}（缺 level） -> 400
  {"error": {"code": "TOOL_VALIDATION_ERROR", "message": "send_voice_alert 缺少必填参数 level"}}
POST /tools/no_such_tool/invoke -> 404
  {"error": {"code": "NOT_FOUND", "message": "工具不存在：no_such_tool"}}
GET /tools -> 200 | {"count": 8, ...}
POST /tools/query_nearby_service_area/invoke -> 200 | {"ok": true, "data": {"radiusKm": 30.0,
  "count": 4, "areas": [{"name": "梅村服务区", "distanceKm": 6.5, ...}]}, "idempotentReuse": false}
```

迟到语义也实测：使用旧时间戳（超过 60s）上报时响应 `late: true`，事件处置落为
`LATE_PENDING`（对该事件回复返回 409 `CONFLICT`），后台补偿任务扫描后转为 `SUPPRESSED`
（`lateCompensated=1`），不会在实时链路推送。

## 6. 启动脚本

`start.ps1` 实测（本机 PowerShell 需要进程级执行策略放行）：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\start.ps1 -Port 8011 -NoInstall
```

真实输出：

```text
==> 启动 uvicorn（PID 22420），等待 /health ...

驾驶疲劳风险处置 Agent 已启动
  健康检查 : http://127.0.0.1:8011/health
  交互演示 : http://127.0.0.1:8011/demo
  API 文档 : http://127.0.0.1:8011/docs
  工具清单 : http://127.0.0.1:8011/tools
  进程 PID : 22420  日志: data\server.log
```

`data/server.log` 中可见 `GET /health 200 OK` / `Uvicorn running on http://127.0.0.1:8011`，
即脚本的「启动 + 健康等待」逻辑真实可用。注意：在沙箱/自动化会话里，脚本 `Start-Process` 出的
子进程会随父命令退出被回收，普通终端中不受影响。Windows PowerShell 5.1 下中文脚本必须以
UTF-8 BOM 保存（仓库内脚本已带 BOM），否则可能解析报错；`install-deps.bat` 已内置
`-ExecutionPolicy Bypass`。

`setup-deps.ps1` 已通过 PowerShell 解析器检查（0 个语法错误），未重复执行完整安装
（依赖已就绪，重复执行会走「探测缺失模块」分支跳过安装）。

## 7. 已知限制与遗留物

- 本机 venv 未安装 `mediapipe`，真实视频链路未实测；`scripts/extract_features.py` 在缺依赖时
  会打印安装提示并以退出码 2 结束（已实测入口行为）。
- 沙箱环境会阻止 pytest 自身创建/删除缓存目录，项目根残留若干 `pytest-cache-files-*` 目录
  （内容为空、已写入 `.gitignore`，不影响运行与评测）。
- `data/*.db` 为运行时数据库，已从交付目录清理；首次启动时自动重建。
- 未测试 Redis 事件总线与 MySQL 存储（默认配置为 memory + SQLite，契约中为可选路径，
  代码中 Redis 失败会自动降级 memory）。
- 未在 ARM/Linux/macOS 上验证；启动脚本面向 Windows PowerShell。

## 8. 复现清单

```text
1. setup-deps.ps1（或 install-deps.bat）安装依赖、生成 fixtures、复制 .env
2. pytest -q                         → 134 passed
3. python scripts/run_eval.py --mode offline    → 全部指标达标
4. uvicorn app.main:app --port 8001  → /health /demo /features/replay /events /chat 可用
5. （可选，需要 key）$env:LLM_ENABLED=true; python scripts/run_eval.py --mode deepseek
```
