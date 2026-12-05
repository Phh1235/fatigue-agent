# 驾驶疲劳风险处置 Agent —— 实施契约（唯一事实源 v1.0）

> 上游依据：`D:\Miscellaneous\比赛\Agent改造包\02_驾驶疲劳风险处置Agent\改造提示词.md`、`源文件清单.md`、`源文件`（只读）。
> 上游事实核对：`D:\Miscellaneous\DSH\项目\_recon\fatigue-source-notes.md`（必读；清单有多处不实，禁止照抄清单结论）。
> 本文件给 `py-fatigue` 实现 Agent 使用；交付物包括最终 README、验证与技术文档。项目名必须叫「驾驶疲劳风险**处置** Agent」。

## 0. 一句话目标

用 Python 从零实现「视频/特征 → 结构化疲劳事件 → 规则判级 → LangGraph 处置（建议休息/超时升级/通知联系人）→ 可解释理由 → 行程报告 → 问答工具」的完整处置 Agent；纯 Python，不碰 Android/C++ 原生层；数字由代码/SQL 计算，LLM 只做措辞；50 条评测集量化工具选择、参数、报告数字、重复打扰、超时升级与延迟。

## 1. 技术栈与运行形态

- Python ≥3.11（本机验证用 3.12.14）；FastAPI + Uvicorn + Pydantic v2；SQLAlchemy 2.x；默认 **SQLite** 单文件（零依赖可跑），`DATABASE_URL` 可切 MySQL 8（文档给 DDL/Compose）；Redis 可选（`EVENT_BUS=memory|redis`、冷却/去重可退化内存实现）。
- LangGraph 1.x（`StateGraph`）做处置状态机；APScheduler 做超时扫描；httpx 调 DeepSeek/Qwen 的 OpenAI 兼容接口；NumPy 计算特征；OpenCV/mediapipe 为**可选依赖**（缺失时特征提取器仍可跑回放/合成数据，文档如实说明）。
- RAG：知识库 JSONL + 自实现 BM25（中文 char-bigram）；可选 bge-m3 语义召回接口预留（默认关闭，`.env` 可配 embedding 服务），不引入重型依赖。
- 端口 8001（避免与项目一冲突）；演示/测试不需要真实 LLM（offline 规则模式），有 `DEEPSEEK_API_KEY` 时启用真实 function calling。

## 2. 目录布局（写域：整个 `fatigue-agent/`）

```
fatigue-agent/
  app/
    main.py            FastAPI 入口/lifespan（建表、scheduler、event consumer）
    config.py          pydantic-settings：路径/DB/LLM/Redis/阈值开关
    schemas.py         事件/特征/上下文/处置/报告/chat 的 Pydantic 模型（严格校验，422）
    db.py              SQLAlchemy engine/session/Base
    models.py          events/disposals/reports/late_events/tool_audit
    features.py        EAR/MAR/PERCLOS/closedDuration/头部姿态/OneEuro/IoU 门控
    vision/
      landmarks.py     LandmarkSource 抽象 + Replay(npz) + Synthetic + MediaPipeFaceLandmarker(可选)
      extractor.py     FeatureExtractor：逐帧 -> FeatureFrame；标定与平滑
    risk/
      rules_engine.py  读取 config/risk_rules.yaml 的决策表 + 上下文修正 + reasons/score
      escalation.py    冷却、超时升级、幂等（可复用 service）
    graph/
      disposal.py      disposal_graph（assess_risk→silent/advise_rest/escalate→await_reply→persist）
      timeout.py       timeout_graph（timeout_check→escalate→persist）
      state.py         AgentState TypedDict
    tools/
      registry.py      8 个工具定义（三段式描述 + JSON schema）+ 执行入口
      impl.py          工具真实实现（查 SQLite/预算数据/写处置记录，全部幂等）
      llm_router.py    意图分类（knowledge/data/mixed/write）＋ LLM function calling 客户端（httpx）
    services/
      event_service.py 校验/去重/幂等/迟到补偿/调用 disposal
      bus.py           EventBus：memory 直调 / redis stream 消费组
      scheduler.py     超时扫描（只升级一次）
      report_service.py SQL 统计 + 模板占位 + LLM 叙事 + 数字校验
      chat_service.py  RAG/工具路由 + 回答 + 引用
      rag.py           BM25 + 可选向量召回 + 重排（规则/LLM 可选）
    api/
      routes.py        /events /trips /features /chat /health /demo 等
  config/
    risk_rules.yaml    决策表（阈值/上下文修正/冷却/超时，可配置）
    knowledge/*.jsonl  知识库（≥30 条：疲劳应对/休息规范/服务区/法规）
    tool_manifest.json 8 工具契约（与 registry 一致，测试校验）
  data/fixtures/*.npz  合成关键点回放（normal/blink/yawn/head_down）
  scripts/gen_fixtures.py / extract_features.py / run_eval.py / demo_replay.py
  tests/               pytest（≥40 用例）
  eval/                golden_set.jsonl(50) + run_eval.py + results/ + report.md
  docs/                02-api.md、03-features.md、04-eval.md、05-verification.md
  requirements.txt, requirements-vision.txt(可选), pytest.ini, .env.example,
  setup-deps.ps1, start.ps1, install-deps.bat, README.md（README 由 Lead 统一风格，py-fatigue 写占位/技术细节）
```

## 3. 事件契约（POST /events）

```json
{
  "eventId": "evt_20261205_0001",
  "vin": "b81332966664",
  "tripId": "T20261205001",
  "timestamp": "2026-12-05T10:32:15.200+08:00",
  "features": {
    "ear": 0.12, "earLeft": 0.11, "earRight": 0.13,
    "mar": 0.32, "perclos30s": 0.42, "perclos60s": 0.18,
    "closedDurationMs": 2600, "yawnCount60s": 1,
    "headPose": {"pitch": 8.5, "yaw": -3.2, "roll": 1.1},
    "gazeOffset": 0.12
  },
  "context": {
    "speedKph": 96.5, "continuousDriveMin": 185, "localTime": "10:32",
    "roadType": "highway", "weather": "clear"
  }
}
```
- Pydantic 严格校验：未知字段拒绝（`extra="forbid"`）；EAR/MAR/perclos 0~1、closedDurationMs 0~60000、continuousDriveMin 0~1440、speedKph 0~240、pitch/yaw/roll -90~90；timestamp 带时区；vin 17 位；tripId 可空（为空生成 `T{yyyymmdd}{seq}` 或按 vin+日期）。
- 幂等：`(vin, timestamp)` 唯一索引；重复请求返回首次结果 + `"duplicate": true`，不重复处置/推送（HTTP 200，不是 409）。
- 迟到（`now - timestamp > 60s`）：仍落库判级，但写入 `late_events` 补偿队列（`processed=false`，后台补偿处置，不触发实时语音），响应标记 `late: true`。
- 响应：
```json
{"eventId":"...","riskLevel":"high","riskScore":78,"reasons":["PERCLOS(30s)=0.42 ≥ 阈值0.30","连续驾驶 185 分钟 ≥ 120 分钟"],
 "disposition":{"branch":"escalate","status":"WAITING","deadline":"2026-12-05T10:32:45+08:00","alerted":true},
 "duplicate":false,"late":false}
```

## 4. 风险判级（config/risk_rules.yaml 决策表，禁止代码硬编码 if-else 判级）

YAML 结构（必须可配置、单测覆盖加载/热读取；引擎只解释表）：
```yaml
version: 1
windows: {perclos_short_s: 30, perclos_long_s: 60, yawn_window_s: 60}
thresholds:
  high:   {perclos30s: 0.50, closedDurationMs: 3000}
  medium: {perclos30s: 0.30, yawnCount60s: 3, perclos60s: 0.15}
context_adjust:
  highway_night: {perclos_scale: 0.85, hours: [[22, 5]]}
  newly_on_highway: {continuousDriveMax: 30, perclos_scale: 1.10}
  urban_low_speed: {speedKphMax: 30, downgrade_one_level: true, distraction_upgrade: true}
cooldown: {same_vin_risk_minutes: 5}
timeout: {await_seconds: 30, escalate_only_once: true}
```
- 判级顺序：high 命中任一即 high；否则 medium 命中任一即 medium；否则 low。上下文修正按上表对阈值缩放/降档（降档最低 low；分心类事件不降档且提级）。
- `riskScore`：0-100 的确定性公式（各命中项按超出比例加权，权重写在 YAML），**不得由 LLM 生成**。
- `reasons`：结构化中文，逐条给出「特征=值 ≥/= 阈值」或「上下文修正」依据；每条必须能追溯到输入的 features/context 字段。
- 同一 vin+风险类型 5 分钟冷却：只抑制**重复推送**，事件仍落库；高危首次升级不受抑制但同窗只升级一次（`escalated_at` 判幂等）。

## 5. 处置流程（LangGraph）

`disposal_graph`（编译后的 StateGraph，节点名固定，测试断言）：
```
START → assess_risk → (条件边 route_by_risk)
   ├─ low   → silent            → persist → END        # 只落库，不打扰
   ├─ medium→ advise_rest → await_reply → persist → END # 推送建议休息（send_voice_alert/recommend_rest），进入 WAITING，deadline=+30s
   └─ high  → escalate    → await_reply → persist → END # 强制提醒（voice）+ 通知紧急联系人（notify_emergency_contact），escalated
```
- 工具只在对应分支可用：`notify_emergency_contact` 仅 escalate 分支；`send_voice_alert` 可用于 advise_rest 与 escalate 两个分支（escalate 需要强制语音提醒）；`recommend_rest` 仅 advise_rest；工具越界调用必须报错（单测）。
- `await_reply`：API 同步流程里没有回复，节点返回 `status=WAITING`（写库 deadline）并结束；用户回复由 `POST /events/{eventId}/reply {reply:"resting|continue"}` 标记，回复 resting → CLOSED；continue → 保持 WAITING 直到超时。
- 超时：APScheduler 每 5s 扫描 `WAITING AND deadline < now AND escalated_at IS NULL` → 调 `timeout_graph` → 升级一次（提醒+通知联系人）→ `escalated_at` 落库；二次扫描不得重复通知（单测断言 notify 次数=1）。
- 冷却：同 vin+风险类型 5 分钟内，`advise_rest` 只落库不重复推送（`suppressed=true` 写处置记录）；高危仍升级一次但同窗不重复通知。
- 落库：`disposals(event_id UNIQUE, branch, status, actions_json, deadline, escalated_at, notify_count, suppressed, created_at)`。

## 6. API 契约

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | /events | 事件接入（§3），触发判级+处置 |
| POST | /events/{event_id}/reply | `{reply:"resting"|"continue"}`，标记 WAITING 的回复 |
| GET | /features/replay?scenario=normal\|blink\|yawn\|head_down&limit=300 | 回放合成 fixtures 并返回逐帧特征（用于联调/演示，不写入 events） |
| GET | /events?vin=&trip_id=&limit= | 事件列表 |
| GET | /trips/{trip_id}/events | 某行程事件 |
| POST | /trips/{trip_id}/report | 生成/重生成行程报告（SQL 统计 + LLM 叙事 + 数字校验） |
| GET | /trips/{trip_id}/report | 读取报告（无则 404） |
| POST | /chat | `{message, vin?, sessionId?}` → 意图/RAG/工具/回答/引用；写工具需明确写入结果 |
| GET | /evaluation/summary | 最近一次评测摘要（可选） |
| GET | /health | `{status, db, llm:"deepseek|offline", version}` |
| GET | /demo | 单文件演示页（回放/事件/报告/聊天） |

错误统一 `{"error":{"code":"VALIDATION_ERROR|NOT_FOUND|CONFLICT|TOOL_FORBIDDEN|INTERNAL","message":"..."}}`；校验失败 422（Pydantic 细节保留但脱敏）。

## 7. 特征计算（必须与提示词公式一致；字段语义固定）

- 左眼索引 `[362,385,387,263,373,380]`、右眼 `[33,160,158,133,153,144]`（**左眼=362 组**；注意上游 `landmark.cpp:301-315` 与 `face.cpp:94-135` 左右命名相反，EAR 对称但字段语义要固定并在 docs/03-features.md 说明）。
- `EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)`，双眼取平均；`earLeft/earRight` 分别输出。
- MAR：`(|p13-p14| + |p61-p291|) / (2 * 脸宽)`（脸宽用左右颧点 234/454 距离归一化），正常<0.3，哈欠>0.6 且持续>1.5s 计 1 次；`yawnCount60s` 为 60s 滑窗内次数。
- PERCLOS 双窗：闭眼判据 `ea < earThreshold`（默认 0.18，可由前 300 帧中位数标定 ×0.55 钳制在 0.12~0.22，`calibrate=true`）；短窗 30s 内闭眼帧占比；长窗 60s；另算 `closedDurationMs`（连续闭眼毫秒，帧间隔按时间戳）。
- 头部姿态：`cv2.solvePnP` 6 个 3D 模型点（鼻尖/下巴/左右眼外角/左右嘴角，坐标写在 `app/features.py` 常量并在文档列出）；焦距≈图宽；用 Rodrigues→RQDecomp3x3 得 pitch/yaw/roll；`pitch>25°` 且视线向下 → 标记分心（distraction）而非疲劳，不得计入疲劳高分。
- 平滑：One Euro（`min_cutoff=1.0, beta=0.05, d_cutoff=1.0`，频率按时间戳计算）；不用卡尔曼。
- 丢帧：相邻帧人脸框 IoU<0.3 时该帧丢弃并重置连续闭眼计数（防止换人/遮脸造成假疲劳）；需有 `frame_gate.py` 或 features 内函数 + 单测。
- 输入帧率不固定：所有窗口按 timestamp 毫秒计算，禁止按固定 30fps 假设。

## 8. 工具（8 个，`config/tool_manifest.json` 与 registry 一致，描述三段式）

1. `query_trip_context(trip_id?|vin?, at?)` read → 当前/指定时刻行程上下文：speedKph、continuousDriveMin、roadType、localTime、weather、tripStartAt。  
   反例：不要用它查历史疲劳次数（query_driver_history）、不要查服务区（query_nearby_service_area）。
2. `query_nearby_service_area(vin, radius_km=20, facilities?)` read → 服务区/休息点列表（名称、距离、是否可休息、营业时间、设施）。  
   反例：不要用它查休息建议话术（recommend_rest）、不要编造不存在服务区。
3. `query_driver_history(vin|driver_id, days=30)` read → 近 N 天行程与高危次数、最近休息时间、疲劳事件摘要（脱敏，不含姓名/手机号）。  
   反例：不要用它查实时状态（query_trip_context）；不要泄露个人身份信息。
4. `send_voice_alert(vin, level, content?)` write-low → 发送语音提醒（模拟通道），返回 alertId/delivered。仅 advise_rest/escalate 分支可调用；同事件只发一次。
5. `recommend_rest(vin, location?, options?)` write-low → 生成休息建议（最近服务区/休息时长/补水），并写处置记录。  
   反例：不要用它发送紧急通知（notify_emergency_contact）。
6. `notify_emergency_contact(vin, reason, contact?)` write-high → 通知紧急联系人（模拟通道），返回 notified/notifiedAt。**仅 escalate 分支**；必须写原因与事件 id；同事件只通知一次。
7. `save_disposal_record(event_id, branch, actions[], outcome)` write → 持久化处置记录（幂等：同 event_id 不重复插入）。  
   反例：不要用它修改风险等级；不要用它代替报告生成。
8. `generate_trip_report(trip_id)` write → 生成/重生成行程报告（内部 SQL 统计 + 模板 + LLM 叙事 + 数字校验），返回 reportId/stats/narrative。  
   反例：不要用它回答知识类问题；不要在报告里手算数字。
- 工具统一返回 `{"ok":true,"data":{...}}` / `{"ok":false,"error":{"code":"...","message":"..."}}`；所有写工具幂等。
- 公开工具列表端点 `GET /tools`（含描述/是否写入/所需上下文），`POST /chat` 的 LLM 模式用 manifest 生成 function schema。

## 9. RAG 与路由

- 知识库 `config/knowledge/*.jsonl`，≥30 条：疲劳成因与危害、20 分钟休息法、服务区使用、咖啡因建议、夜间/高速行车规范、连续驾驶 4 小时法规、应急车道/报警、疲劳自评量表、常见误区（抽烟/开窗无效等）；字段 `{id,title,content,category,source}`。
- 检索：char-bigram BM25 top8 →（可选 bge-m3 向量召回 top8，默认关闭）→ 去重 → 规则重排/可选 LLM 重排 → top3；返回带出处。
- Chat 路由硬规则（`llm_router.py`）：
  - 实时数据类（我的、当前、这趟、最近、刚才、现在、还有多远、服务区在哪）→ 必须走工具，禁止 RAG 回答实时数据；
  - 知识类（为什么、怎么办、正确做法、规定）→ 知识库；混合类 → 先工具取事实再知识话术；
  - 意图不确定时保守走工具或追问，不得编造。
- 回答要求：引用知识库时标「来源：{title}」；数字必须来自工具/SQL 结果（报告数字校验同规则）；不复述原始 JSON。

## 10. 行程报告（数字与措辞分离）

- 统计由 SQL 完成（`report_service.py`）：行程时长、事件总数、high/medium/low 次数、最大 PERCLOS30s、最长闭眼 ms、哈欠次数、平均车速、高危时间点、主要 reasons 频次。写入 `trip_reports.stats_json`。
- 叙事：模板占位（offline 模式）或 LLM（deepseek 模式）只允许引用 stats 中的数字；生成后 `validate_report_numbers(narrative, stats)`：提取所有数字（允许 0-100 百分数、分钟、次数、日期），每个数字必须在 stats 值集合中（含格式化变体），否则重写 ≤2 次；仍失败则回退纯模板叙事。`number_check={passed, violations, rewrites}` 随报告返回并在评测中统计（目标 100%）。
- 证据：报告返回 `evidence`：事件 id 列表与触发时间，支持追溯。

## 11. 数据模型（SQLAlchemy，SQLite 默认，MySQL 兼容）

- `events(id PK, event_id UNIQUE, vin, trip_id, ts, features_json, context_json, risk_level, risk_score, reasons_json, created_at, UNIQUE(vin, ts))`
- `disposals(id PK, event_id UNIQUE FK, branch, status(SILENT/WAITING/CLOSED/ESCALATED), actions_json, deadline, escalated_at, notify_count, suppressed, created_at, updated_at)`
- `trip_reports(id PK, trip_id UNIQUE, stats_json, narrative, number_check_json, evidence_json, created_at)`
- `late_events(id PK, event_id, arrived_at, processed)`
- `tool_audit(id PK, tool_name, params_digest, side_effect, ok, latency_ms, created_at)`（工具执行统一审计）
- 启动时 `Base.metadata.create_all`（demo）；MySQL 部署 SQL 放 `deploy/`（可选，若时间不够则文档说明）。

## 12. 回放 fixtures（可复现，替代 NTHU-DDD 真实视频）

- `scripts/gen_fixtures.py`：确定性生成 4 个场景 npz（正常/眨眼/哈欠/低头分心），每 300 帧、15fps=20s；`landmarks[T,468,3] float32`、`timestamps_ms[T]`、`face_bbox[T,4]`、`labels{T}_`：如 `frames`。合成规则：
  - normal：EAR≈0.30±0.02（眨眼 3 次/分，峰值 0.10 持续 120ms）、MAR≈0.2；头姿小抖动（±3°）。
  - blink：每 5s 闭眼 1 次×800ms；EAR 下探 0.08。
  - yawn：第 5/10/15s 各一次 MAR 0.75 持续 2s（>1.5s 计次），头姿 +10° pitch。
  - head_down：pitch 30° 持续 8s，EAR 正常（验证「低头≠疲劳」不与疲劳高分混淆）。
- 生成器必须是**代码生成**而非手写大文件；npz 可提交（每个 <2MB）。
- 单测：4 场景经 FeatureExtractor → 断言 blink 场景 PERCLOS30s>0.15、closedDurationMs≥800；yawn 场景 yawnCount60s≥3、MAR 峰值>0.6；head_down 场景 pitch>25 且 riskLevel 不因低头单独升 high；normal 场景不产生疲劳事件。
- 真实视频/摄像头：`scripts/extract_features.py --video/--image` 用 MediaPipe（可选依赖，若 `mediapipe` 1.3.0 API 不兼容要在 docs 写清实测结果与替代方案），产物 CSV；不提交视频。

## 13. 演示页面 /demo

单文件 HTML（无构建）：场景回放（4 个 fixtures）→ 显示特征曲线/判级结果 → 一键注入高危事件 → 展示处置分支与倒计时 → 报告生成 → Chat 问答（含工具轨迹与引用）。离线可用（无外网依赖），后端 SSE 或轮询均可，简单优先。

## 14. 评测（50 条 golden，`eval/`）

`eval/golden_set.jsonl` 每行：
```json
{"id":"F01","category":"tool_selection|param_fill|report_accuracy|duplicate_disturbance|timeout_escalation|latency",
 "message":"我最近30天疲劳了几次？","vin":"b81332966664","context":{...},
 "expect_tools":["query_driver_history"],"expect_params":{"vin":"b81332966664","days":30},
 "expect_refusal":false,"note":"..."}
```
- 配额：tool_selection 20（8 工具每个 ≥2 + 易混对）、param_fill 10、report_accuracy 5（生成 5 份报告并校验数字）、duplicate_disturbance 5（重复事件/冷却窗口推送次数=0）、timeout_escalation 5（超时升级次数=1）、latency 5（50 次 /events 端到端时延 P95 目标 <1.5s，记录真实值）。
- 两种模式：`--mode offline`（确定性路由基线，CI 必跑）；`--mode deepseek`（真实 function calling，需 Key；记录 token 与时延）。工具执行在评测中使用真实实现 + 临时 SQLite（不依赖外网），报告指标：工具选择准确率、参数正确率、报告数字准确率（目标 100%）、重复打扰率（目标 0）、超时升级成功率（目标 100%）、P95。
- 输出 `eval/results/{mode}.json` + `eval/report.md`；失败用例逐条列原因。

## 15. 测试矩阵（pytest 全绿，≥40 用例）

- 特征：EAR/MAR 公式（手算向量断言）、PERCLOS 双窗、closedDurationMs 跨帧、OneEuro 平滑、IoU 门控丢帧、头部姿态低头≠疲劳、4 场景 fixtures 断言。
- 判级：YAML 决策表边界（high/medium/low 各阈值上下）、上下文修正（高速夜间/刚上高速/市区低速降档+分心提级）、reasons 可追溯、riskScore 单调性。
- 事件：严格校验 422、幂等重复、迟到补偿、tripId 生成。
- 处置：三条分支、工具越权（如 silent 分支调 notify → TOOL_FORBIDDEN）、WAITING 回复 resting/continue、超时只升级一次（mock scheduler 时间）、冷却抑制。
- API：全部端点 200/404/422、/health、/demo、/features/replay 四场景。
- 报告：SQL 统计正确（含边界）、数字校验拦截伪造数字、重写回退、同 trip 重复生成幂等。
- RAG：BM25 命中、实时问题禁止走 RAG、知识问题不调工具、引用出处存在、无知识命中时如实说不知道。
- 工具：三段式描述存在、写工具幂等、审计落库、LLM 路由（offline 规则）覆盖 8 工具。
- 评测器：golden 加载、指标计算、报告生成。
- 可选 e2e：真实 LLM（`@pytest.mark.llm`，无 Key skip）。

## 16. 环境与启动

- `.env.example` 全字段默认可跑（offline 模式）：`APP_PORT=8001`、`DATABASE_URL=sqlite:///./data/fatigue.db`、`EVENT_BUS=memory`、`SCHEDULER_ENABLED=true`、`LLM_ENABLED=false`、`LLM_BASE_URL=https://api.deepseek.com`、`LLM_MODEL=deepseek-chat`、`LLM_API_KEY=`、`REDIS_URL=`、`EMBEDDING_ENABLED=false`、`KNOWLEDGE_DIR`、`FIXTURE_DIR`。
- `setup-deps.ps1`：复制参考实现（`D:\Miscellaneous\DSH\项目\procure-agent\python-agent\setup-deps.ps1`）并改 probe；镜像阿里云；`.venv` 建在项目内，uv/pip 缓存目录在项目内（沙箱限制，uv 用户目录不可写）。requirements：fastapi/uvicorn/pydantic/pydantic-settings/httpx/numpy/pyyaml/sqlalchemy/apscheduler/redis/pytest/pytest-asyncio/python-dateutil；vision 可选：opencv-python-headless/mediapipe（在 `requirements-vision.txt`，安装失败不阻塞主流程）。
- `start.ps1`：装依赖（幂等）→ 启动 uvicorn :8001 → 等 /health → 打印演示地址；`install-deps.bat` 同参考实现。
- 开发时 Python 解释器：`D:\Miscellaneous\DSH\项目\_scratch\uv-python\cpython-3.12.14-windows-x86_64-none\python.exe`（或项目 `.venv`，用 setup-deps.ps1 创建）。所有 HTTP 测试用 Python（PowerShell TLS 问题），下载/访问外网由 Lead 协调。

## 17. 诚实边界（必须写进 docs）

- 上游 Android App 是 C++/NDK 原生弱疲劳提示（5px 二值闭眼判据+120 帧计数），本项目不是它的移植；上游**有** `myMethod(String)` 每帧回传 "open"/"close"，但无结构化事件、无量化特征、无姿态估计、无处置闭环；清单中「无任何数据回传」不成立，必须按 `_recon/fatigue-source-notes.md` 表述。
- 未使用 NTHU-DDD 真实视频（体积/版权/时间），用**确定性合成关键点 fixtures**验证特征链路；不得声称达到论文级检测精度，不得出现「YawDD 准确率 95%+」等未测量数字。
- 不训练检测模型（不引入深度学习推理框架依赖），特征+规则+LLM 编排；项目与业务文档不堆砌底层框架术语、不写未实际使用的技术名。
- MediaPipe 1.3.0 新 API 可用性以实测为准；不可用时回放链路仍完整，文档说明真实视频接入的替换点。
- LLM 只做路由/措辞/报告叙事，**所有数值来自 SQL/特征计算**；离线规则基线不等于真实模型能力。
- Redis/MySQL/TimescaleDB 为生产可选组件，本机验证以 SQLite+内存总线为准，Compose 仅供部署参考（未实测要写明）。
