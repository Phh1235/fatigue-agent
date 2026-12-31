# 驾驶疲劳风险处置 Agent：架构详解

> 本文是 `README.md` 的补充：README 讲「是什么、怎么跑」，本文讲「数据怎么流动、判断在代码哪里、状态怎么迁移」。指标口径以 `docs/03-features.md`、`docs/00-contract.md` 为准，评测数字见 `eval/report.md`。

## 1. 分层视图

系统是纯 Python 服务（端口 8001），自上而下分 7 层；特征与判级是纯函数，便于单测手算。

```text
⑦ 问答层  chat_service.py · rag.py · llm_router.py
   意图路由 data/knowledge/mixed → 工具事实 或 BM25 知识 → 答复
⑥ 报告层  report_service.py
   SQL 统计 → 模板/LLM 叙事 → 数字校验（失败重写 ≤2 次 → 回退模板）
⑤ 工具层  tools/registry.py · impl.py · tool_manifest.json
   8 工具：三段式描述 / JSON Schema / 分支权限 / 幂等 / 审计
④ 处置层  graph/disposal.py · graph/timeout.py · services/scheduler.py
   LangGraph 双图：三分支处置 + WAITING 超时升级（只升一次）
③ 判级层  risk/rules_engine.py · risk/escalation.py · risk_rules.yaml
   YAML 决策表 + 上下文修正 → high/medium/low + reasons + riskScore
② 事件层  services/event_service.py · schemas.py · models.py
   严格校验 / 幂等落库 / 迟到判定 / 触发处置
① 视觉/特征层  vision/landmarks.py · vision/extractor.py · features.py
   468 点关键点 → EAR/MAR/双窗 PERCLOS/闭眼毫秒/头姿 → FeatureFrame
```

## 2. 端到端数据流

### 2.1 事件流（核心链路）

```text
关键点源（npz 回放 / 合成 / 可选摄像头）
 → vision/landmarks.py 提供 [T,468,3] + timestamps_ms + face_bbox
 → vision/extractor.py 逐帧调 features.py → FeatureFrame
POST /events → schemas.EventIn 严格校验（额外字段拒绝）
 → event_service：幂等 (vin,timestamp) / 迟到 >60s / 判级 / 处置
 → disposal_graph：low 静默、medium 建议休息、high 升级
 → events / disposals / tool_audit 落库；APScheduler 每 5s 跑 timeout_graph 升级 WAITING 超时事件（只一次）
```

### 2.2 问答与报告流

```text
POST /chat → chat_service 路由：knowledge→BM25；data→工具；mixed→先工具后知识
POST /trips/{id}/report → build_stats（SQL 统计）→ 模板/LLM 叙事 → validate_report_numbers（失败重写 ≤2 次 → 回退模板）
```

## 3. 模块职责

| 模块 | 职责 | 关键函数/常量 |
|---|---|---|
| `app/features.py` | 全部特征公式，不依赖帧率 | `compute_ear`、`compute_mar`、`head_pose`、`OneEuroFilter`、`FeatureExtractor.process_frame` |
| `app/vision/landmarks.py` | 关键点来源：npz 回放 / 确定性合成 / 可选 MediaPipe（468 点） | `ReplayLandmarkSource`、`SyntheticLandmarkSource`、`MediaPipeLandmarkSource` |
| `app/vision/extractor.py` | 把来源接到 `FeatureExtractor`，输出帧序列 | `extract_frames`、`replay_scenario` |
| `app/schemas.py` | 入参/出参契约，`extra="forbid"` 严格模式 | `FeaturePayload`、`EventContext`、`EventIn`、`EventAcceptedOut` |
| `app/services/event_service.py` | 校验、幂等、迟到、落库、调用判级与处置 | `process_event`、`reply_event` |
| `app/risk/rules_engine.py` | 读 YAML、判级、上下文修正、reasons/riskScore | `RulesEngine.evaluate`、`load_rules` |
| `app/risk/escalation.py` | 冷却查询、升级判定辅助 | `branch_for_risk`、`recent_advise_push`、`recent_escalation` |
| `app/graph/disposal.py` | 处置图（三分支 + 等待回复） | `build_disposal_graph`、`run_disposal` |
| `app/graph/timeout.py` | 超时升级图 | `build_timeout_graph`、`run_timeout_check` |
| `app/services/scheduler.py` | 每 5s 扫描 WAITING 超时、补偿迟到事件 | APScheduler 任务 |
| `app/tools/registry.py` | manifest 加载、参数校验、分支权限、幂等、审计 | `check_branch`、`call_tool`、`params_digest` |
| `app/tools/impl.py` | 8 个工具的业务实现 | `query_trip_context` 等 |
| `app/tools/llm_router.py` | 规则/LLM 意图分类与工具规划 | `classify_intent`、`plan_tool_calls` |
| `app/services/report_service.py` | 行程统计、叙事生成、数字校验 | `build_stats`、`validate_report_numbers` |
| `app/services/chat_service.py` | 问答总入口与离线答复 | `chat` |
| `app/services/rag.py` | 自实现中文 char-bigram BM25 | `KnowledgeBase.search`、`retrieve` |
| `app/models.py` | 5 张表：events/disposals/trip_reports/late_events/tool_audit | 见 §11 |

## 4. 事件契约

### 4.1 字段

| 分组 | 字段 | 约束/含义 |
|---|---|---|
| 标识 | `eventId` | 全局唯一事件 ID |
| 标识 | `vin` | 17 位车架号 |
| 标识 | `tripId` | 可空；不传自动生成 `T{yyyymmdd}{序号}`，同车 2 小时内沿用最近行程号 |
| 标识 | `timestamp` | ISO-8601，必须带时区 |
| 特征 | `ear / earLeft / earRight` | 双眼平均与左右眼 EAR |
| 特征 | `mar` | 嘴部纵横比 |
| 特征 | `perclos30s / perclos60s` | 时间加权双窗 PERCLOS |
| 特征 | `closedDurationMs` | 连续闭眼毫秒，0–60000 |
| 特征 | `yawnCount60s` | 60s 窗口哈欠次数 |
| 特征 | `headPose.{pitch,yaw,roll}` | 角度，−90~90 |
| 特征 | `gazeOffset` | 视线偏移代理量 |
| 上下文 | `speedKph` | 0–240 |
| 上下文 | `continuousDriveMin` | 0–1440 |
| 上下文 | `localTime` | 本地时间，用于夜间修正 |
| 上下文 | `roadType` | highway / urban / 其他 |
| 上下文 | `weather` | 用于报告与上下文展示 |

### 4.2 校验、幂等与迟到

- **校验**：Pydantic 严格模式，未知字段直接拒绝（`extra="forbid"`），越界返回 422 `VALIDATION_ERROR`，details 脱敏。
- **幂等**：`(vin, timestamp)` 唯一约束；重复事件不再判级、不再推送、不再写处置，返回首次结果并置 `duplicate=true`，HTTP 200。
- **迟到**：`now - timestamp > 60s` 视为迟到；事件仍落库、仍判级，但不触发实时语音/联系人，处置写 `LATE_PENDING` 并进 `late_events` 补偿队列（`processed=false`），响应 `late=true`。
- **响应**：`riskLevel`、`riskScore`、`reasons[]`、`disposition{branch,status,deadline,escalatedAt,notifyCount}`、`duplicate`、`late`。

## 5. 特征层：公式与实现位置

窗口按 `timestamps_ms` 计算，不假设固定帧率；阈值与 `docs/03-features.md` 一致。

| 特征 | 公式/定义 | 实现位置 | 关键阈值 |
|---|---|---|---|
| EAR | `EAR=(|p2−p6|+|p3−p5|)/(2·|p1−p4|)`，左右平均；左眼 `[362,385,387,263,373,380]`、右眼 `[33,160,158,133,153,144]` | `features.py:compute_ear` / `eye_aspect_ratio` | 默认 0.18；前 300 帧中位数 ×0.55 校准，钳制 0.12–0.22 |
| MAR | `MAR=(|p13−p14|+|p61−p291|)/(2·|p234−p454|)`，脸宽归一 | `features.py:compute_mar` | 哈欠 0.6，持续 ≥1.5s 记 1 次 |
| PERCLOS | 窗口内闭眼覆盖时长 / 窗口总时长；30s 与 60s 双窗，闭眼区间与窗口求交累加 | `features.py:_perclos`、`_update_window` | 高危 30s 窗 0.50；中危 30s 0.30、60s 0.15 |
| 连续闭眼 | 首帧 closed 到当前帧时间差；睁眼或丢帧重置 | `features.py:process_frame` | 高危 3000ms（上游「120 帧」的时间化表达） |
| 头姿 | 6 点 `[1,152,33,362,61,291]`，solvePnP → Rodrigues → RQDecomp3x3 | `features.py:head_pose`、`POSE_LANDMARK_IDX`、`FACE_3D_MODEL` | `pitch>25°` 且视线向下 → `distraction=true` |
| OneEuro | `OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)` | `features.py:OneEuroFilter` | 判定用未滤波原始 EAR/MAR，避免相位滞后 |
| IoU 门控 | 相邻帧人脸框 `IoU<0.3` 视为丢失/切换，`dropped=true` 并重置连续闭眼计数 | `features.py:bbox_iou`、`process_frame` | 0.3 |

设计取舍：眼睛/嘴部纵横比都是「比值」，对脸的大小、镜头远近不敏感；PERCLOS 按时间而非帧计数，15fps 与 30fps 输入得到同一口径。上游是逐帧 open/close 的简单二值化提示，本项目把它升级为可手算的量化特征。

## 6. 判级层：YAML 决策表

规则全部在 `config/risk_rules.yaml`，代码只做通用解释，禁止硬编码 if-else。

| 段 | 内容 |
|---|---|
| `windows` | `perclos_short_s: 30`、`perclos_long_s: 60`、`yawn_window_s: 60` |
| `thresholds.high` | `perclos30s: 0.50`，`closedDurationMs: 3000` |
| `thresholds.medium` | `perclos30s: 0.30`，`yawnCount60s: 3`，`perclos60s: 0.15` |
| `thresholds.low` | 空（未命中 high/medium 即 low） |
| `context_adjust` | 见 §6.1 |
| `distraction` | `pitchDeg: 25.0`，低头只算分心，不计入疲劳高分 |
| `scoring` | 权重 perclos30s 40、perclos60s 20、closedDurationMs 25、yawnCount60s 15；归一化分母 0.50 / 0.15 / 3000 / 3 |
| `cooldown` | `same_vin_risk_minutes: 5`，同车同风险等级 5 分钟内只推送一次；事件仍落库，处置 `suppressed=true` |
| `timeout` | `await_seconds: 30`、`escalate_only_once: true` |

### 6.1 判级顺序与上下文修正

1. **基础判定**：high 阈值任一命中 → high；否则 medium 任一命中 → medium；否则 low。
2. **上下文修正**（`rules_engine` 通用解释，不写死规则名）：
   - `highway_night`：高速 + 本地时间 22:00–05:00，`perclos_scale 0.85`（阈值下调，更敏感）；
   - `newly_on_highway`：连续驾驶不足 30 分钟，`perclos_scale 1.10`（阈值上调，避免刚上高速误报）；
   - `urban_low_speed`：市区 + 车速 <30 km/h，允许降一档（最低 low），同时开启「分心提级」。
3. **分心处理**：pitch>25° 且视线向下 → 记 `distraction`；不单独触发疲劳 high，只在市区低速场景与疲劳叠加时提级。
4. **riskScore**：`Σ weight_i × clamp(feature_i / normalizer_i, 0, 1)`，确定性计算，LLM 不得生成。
5. **reasons**：每条可回溯到输入字段与阈值（如「PERCLOS30s=0.620 ≥ 高危阈值 0.425」），用于报告证据与演示解释。

## 7. 处置层：LangGraph 双图

### 7.1 disposal_graph（事件处置）

| 节点 | 职责 | 出口 |
|---|---|---|
| `assess_risk` | 调判级层，写 riskLevel/riskScore/reasons | 条件边 `route_by_risk` |
| `silent` | low：只记录，不打扰 | → `persist` |
| `advise_rest` | medium：语音提醒 + 休息建议 | → `await_reply` |
| `escalate` | high：语音提醒 + 通知紧急联系人 | → `await_reply` |
| `await_reply` | 写 WAITING、deadline（+30s）、notifyCount；回复 `resting`→CLOSED，`continue`→保持 WAITING，不可回复状态返回 409 | → `persist` |
| `persist` | 保存处置记录，供回复/超时/报告使用 | → END |

```text
START → assess_risk ─┬─ low    → silent      → persist → END
                     ├─ medium → advise_rest → await_reply → persist → END
                     └─ high   → escalate    → await_reply → persist → END
```

### 7.2 timeout_graph（超时升级）

| 节点 | 职责 |
|---|---|
| `timeout_check` | 判断处置是否 `WAITING` 且 `deadline<now` 且 `escalated_at IS NULL` |
| `escalate` | 提醒 + 通知联系人，写 `escalated_at`、`notify_count=1` |
| `persist` | 落库为 `ESCALATED` |

APScheduler 每 5s 扫描。升级条件包含 `escalated_at IS NULL` 且升级时写入该字段，第二次扫描不会再命中同一事件，从机制上保证「只升级一次」；单测断言通知次数=1。5 分钟冷却是「同车 + 同风险等级」的重复打扰抑制，只影响推送，不影响事件落库与报告统计。

## 8. 工具层

### 8.1 权限矩阵（allowedBranches 以最终实现为准）

| 工具 | 读/写 | sensitive | silent | advise_rest | escalate | 对话直调 |
|---|---|---|---|---|---|---|
| `query_trip_context` | 读 | 否 | ✓ | ✓ | ✓ | ✓ |
| `query_nearby_service_area` | 读 | 否 | ✓ | ✓ | ✓ | ✓ |
| `query_driver_history` | 读 | 否 | ✓ | ✓ | ✓ | ✓ |
| `send_voice_alert` | 写 | 否 | ✗ | ✓ | ✓ | ✓ |
| `recommend_rest` | 写 | 否 | ✗ | ✓ | ✗ | ✓ |
| `notify_emergency_contact` | 写 | **是** | ✗ | ✗ | ✓ | ✓ |
| `save_disposal_record` | 写 | 否 | ✓ | ✓ | ✓ | ✓（persist 内部调用） |
| `generate_trip_report` | 写 | 否 | ✓ | ✓ | ✓ | ✓ |

- 校验点 `app/tools/registry.py:check_branch`：`branch` 为空（对话直调）不校验；处置图内调用时若不在 `allowed_branches` 内，抛 `TOOL_FORBIDDEN`（403）并写审计 `ok=false`。
- 每个工具有三段式描述（`description` / `usage` / `notUsage`）与严格 JSON Schema（`additionalProperties: false`）。
- 写工具幂等键为「工具名 + 参数摘要 + event_id/branch」，重复调用返回首次结果并置 `idempotentReuse=true`；每次调用写 `tool_audit`。

### 8.2 写操作防误触

- `notify_emergency_contact` 只允许 `escalate`，杜绝「只提醒不升级」或「中危误呼联系人」。
- `recommend_rest` 只允许 `advise_rest`，避免高危场景用「建议休息」代替升级。
- `send_voice_alert` 允许中危与高危，但不允许 silent，保证无风险行程不被噪音打扰。

## 9. 报告层：数字与措辞分离

```text
events / disposals（SQL）
 → build_stats：时长、事件总数、高/中/低危数、最大 PERCLOS30s、最长闭眼 ms、
                哈欠次数、平均车速、高危时间点、主要 reasons 频次
 → 叙事：无 LLM 用 template_narrative；有 LLM 用 _generate_narrative（只引用 stats 数字）
 → validate_report_numbers：抽取叙事数字（含百分比/分钟/次数/日期变体），
    逐个在 stats 值集合中查找；失败重写 ≤2 次，仍失败回退模板
 → numberCheck{passed,violations,rewrites,fallback,narrativeSource,reportVersion,checkedNumbers}
 → evidence{eventIds, highRiskEvents, source: "events / disposals 表 SQL 统计（非模型生成）"}
```

同一 `trip_id` 的 `trip_reports` 唯一，重复生成幂等覆盖；证据只列真实存在的事件 ID。

## 10. 问答层：RAG 路由硬规则

| 用户输入特征 | 路由 | 约束 |
|---|---|---|
| 实时数据（我的 / 当前 / 这趟 / 最近 / 刚才 / 现在 / 还有多远 / 服务区在哪） | 必须走工具，禁止 RAG | 工具取数后模板措辞，数字不重排 |
| 知识（为什么 / 怎么办 / 正确做法 / 规定） | RAG（BM25 top3） | 回答标注「来源：{title}」，无命中如实说未收录 |
| 混合（如「我这趟怎么样，该怎么休息」） | 先工具取事实，再知识补充 | 事实与知识分区呈现 |
| 不确定 | 保守走工具或追问 | 不编造 |

检索：`config/knowledge/fatigue_basics.jsonl` 共 32 条（8 类）→ 中文 char-bigram BM25 召回 8 条（k1=1.5、b=0.75）→ 去重 → 重排 → top3；可选向量检索默认关闭。

## 11. 存储

| 表 | 关键字段/约束 | 用途 |
|---|---|---|
| `events` | `event_id` UNIQUE、`(vin, timestamp)` UNIQUE、features/context JSON、risk_level/score、reasons_json | 事件事实与判级结果 |
| `disposals` | `event_id` UNIQUE、branch、status(SILENT/WAITING/CLOSED/ESCALATED)、actions_json、deadline、escalated_at、notify_count、suppressed | 处置闭环 |
| `trip_reports` | `trip_id` UNIQUE、stats_json、narrative、number_check_json、evidence_json | 行程报告 |
| `late_events` | event_id、arrived_at、processed | 迟到事件补偿 |
| `tool_audit` | tool_name、params_digest、side_effect、ok、latency_ms | 工具调用审计 |

默认 SQLite + 内存事件总线；可切 MySQL 8 / Redis（连接失败自动降级内存，不阻塞事件主链路）。

## 12. 可扩展点

- **新特征**：`app/features.py` 加纯函数 + 单测，YAML 增加阈值/权重即可进入判级，无需改处置图。
- **新判级规则**：只改 `config/risk_rules.yaml`，`rules_engine` 通用解释。
- **新工具**：`config/tool_manifest.json` 注册（描述/权限/参数 schema）→ `app/tools/impl.py` 实现，registry 自动获得校验/权限/幂等/审计。
- **新报告维度**：扩展 `build_stats` 与模板，数字校验自动覆盖新增字段。
- **真实视觉输入**：替换 `MediaPipeLandmarkSource` 即可接摄像头，回放/合成链路保持不变。

## 13. 诚实边界

1. **没有任何检测网络训练环节**：全部特征由几何公式与规则计算，不依赖学习权重；未使用 NTHU-DDD、YawDD 等公开数据集评测精度。
2. **合成 fixtures 是装配验证**：`data/fixtures/*.npz` 由脚本确定性生成，用于验证公式、时间窗、判级与状态机，不能外推真实道路检出率。
3. **旧版只做了简单二值化提示**：旧版是 Android + C++ 原生实现的弱疲劳提示 Demo（逐帧 open/close 回传）。本次 AI 化改造采用重做后端的路线，新增的量化特征、判级与 Agent 编排不等同于旧版能力。
4. **视觉真实链路未实测**：本机未安装 MediaPipe 依赖，`MediaPipeLandmarkSource` 未跑真实视频；回放与合成链路独立可跑（见 `docs/05-verification.md`）。
5. **存储可选路径**：本机验证 SQLite + 内存总线；MySQL/Redis 为可选配置，未做端到端联调。
6. **LLM 职责有限**：只做意图分类、工具选择与措辞/叙事；风险分数与统计数字全部由确定性代码与 SQL 生成，失败回退规则模板。
7. **评测是装配验证**：`eval/report.md` 的指标说明工具链是否按契约工作，不代表真实驾驶场景的检测精度。
