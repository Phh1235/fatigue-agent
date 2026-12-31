# 驾驶疲劳风险处置 Agent

> **项目性质：老项目 AI 化改造。** 本项目是对本人此前完成的非 AI「驾驶疲劳弱提示 App」的 AI 化改造：保留驾驶疲劳监测与提醒的业务场景，重做后端并新增完整的智能体闭环。本仓库交付改造后的 Python 后端与演示，旧版 Android / C++ 源码不在本仓库中。

| 对比 | 原先（旧版非 AI 项目） | 现在（本次 AI 化改造，本仓库交付） |
|---|---|---|
| 产品形态 | Android + C++ 原生实现的驾驶疲劳弱提示 Demo | FastAPI + SQLAlchemy（SQLite）后端、LangGraph 编排、单文件 HTML 演示页，可离线运行，配置密钥后启用 DeepSeek |
| 疲劳识别 | 眼睛区域二值化 + 5px 闭眼像素 + 120 帧计数，逐帧回传 `open` / `close` | EAR / MAR / 双窗 PERCLOS（按时间戳）/ 连续闭眼毫秒 / 哈欠次数 / 6 点 solvePnP 头姿；输出可回溯的确定性 `riskScore` |
| 判级与处置 | 单一闭眼提示，无结构化事件、无处置闭环、无报告与问答 | YAML 决策表判级；LangGraph 双图编排「研判—分流—处置—超时升级」；8 个工具带分支权限、写操作幂等与审计；报告做 SQL 对账和数字校验；知识与实时数据分流问答 |
| 工程与评测 | 原先没有后端服务、工具权限或 Agent 离线回归 | 新增 30s 超时仅升级一次 / 5min 冷却、DeepSeek Function Calling 可选、BM25 知识库、离线规则回退，以及 50 条固定场景的回归评测 |

改造后的主链路：
**关键点 → 量化特征 → 疲劳事件 → YAML 决策表判级 → LangGraph 双图处置 → 行程报告 → 知识问答**。

- 后端：FastAPI + SQLAlchemy(SQLite) + LangGraph 1.x + APScheduler + httpx(DeepSeek function calling)
- 前端演示：单文件 HTML（`GET /demo`，无 CDN、离线可用）
- 默认配置**离线可跑**（`LLM_ENABLED=false`），配置 key 后启用 DeepSeek 工具选择/叙事/问答
- 改造方式：不是在旧 App 外包一层 LLM，而是在保留业务场景的前提下重做特征、判级、处置、工具、报告与问答后端；旧版 Android / C++ 代码不随本仓库分发

## 为什么做这个项目

旧版 App 的疲劳判断是「眼睛区域二值化 + 5px 闭眼像素 + 120 帧计数」，只有每帧回传的
`open/close` 字符串，没有结构化事件、没有量化特征、没有姿态估计、没有处置闭环、没有报告与问答。
本次 AI 化改造保留疲劳监测与提醒场景，把后端升级成一个可评测的 Agent 系统：

- **特征层**：EAR / MAR / 双窗 PERCLOS（按时间戳）/ 连续闭眼毫秒 / 哈欠次数 / 6 点 solvePnP 头姿，
  全部可单测手算；
- **判级层**：`config/risk_rules.yaml` 决策表驱动（阈值、上下文修正、冷却、超时），
  禁止在代码里硬编码 if-else 判级，reasons 每条可追溯；
- **处置层**：LangGraph 双图（`disposal_graph` 三分支 + `timeout_graph` 超时升级），
  WAITING 超时 30s 只升级一次，5 分钟冷却只抑制重复推送、事件仍落库；
- **工具层**：8 个工具（查询/预算/提醒/通知/处置记录/报告），三段式描述 + JSON schema 参数校验 +
  分支权限（越权 403）+ 写工具幂等 + 全量审计；
- **报告层**：SQL 统计 → 模板/LLM 叙事 → **数字校验**（叙事中每个数字必须能在统计中找到，
  失败重写 ≤2 次后回退模板）；
- **问答层**：实时数据问题强制走工具（禁 RAG），知识问题走 BM25 知识库（32 条，带来源），
  混合问题先工具后知识，无命中如实说「未收录」。

## 架构

```
                    ┌─────────────────────────────────────────────────────────┐
关键点源             │  app/vision/                                             │
(npz/合成/摄像头) ──▶│  landmarks.py → extractor.py ── FeatureFrame ─┐          │
                    └───────────────────────────────────────────────┼──────────┘
                                                                    ▼
 POST /events ──▶ event_service（严格校验/幂等/迟到判定）──▶ rules_engine（YAML 决策表）
                                                                    │
                                                                    ▼
                    disposal_graph（LangGraph）: assess_risk ─┬─ silent → persist
                                                             ├─ advise_rest → await_reply → persist
                                                             └─ escalate → await_reply → persist
                                                                    │
                            tools（8 个，权限/幂等/审计）◀──────────┘
                                                                    │
 APScheduler 每 5s ──▶ timeout_graph: timeout_check → escalate → persist（只升级一次）
                                                                    │
 POST /chat ──▶ 意图路由 ──┬─ 写/数据 → 工具调用（DeepSeek function calling / 规则回退）
                           ├─ 知识 → BM25 知识库（带来源）
                           └─ 混合 → 先工具后知识
                                                                    │
 trip_reports ◀── report_service（SQL 统计 → 叙事 → validate_report_numbers）
```

数据表：`events`（`(vin, timestamp)` 唯一）、`disposals`（`event_id` 唯一）、`trip_reports`
（`trip_id` 唯一）、`late_events`、`tool_audit`。

## 快速开始

```powershell
# 1. 安装依赖（首次；也可直接双击 install-deps.bat）
.\install-deps.bat            # 或：.\setup-deps.ps1  （需要视觉可选依赖加 -Vision）

# 2. 启动（默认 8001，离线模式）
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force   # 本机脚本未签名时
.\start.ps1                   # 或直接：.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8001
```

最省事：**双击 `start.bat`**（内部用 `-ExecutionPolicy Bypass` 调 start.ps1，Windows PowerShell 5.1 / 7 都可）。

> Windows 自带 PowerShell 5.1 **不支持 `&&`**（`cd a && .\start.ps1` 会报「标记“&&”不是此版本中的有效语句分隔符」），请逐行执行或直接用 `start.bat`。

打开：

- 交互演示：<http://127.0.0.1:8001/demo>
- API 文档：<http://127.0.0.1:8001/docs>
- 工具清单：<http://127.0.0.1:8001/tools>
- 健康检查：<http://127.0.0.1:8001/health>

`.env` 默认 `LLM_ENABLED=false`，全部走确定性规则与模板；如需启用 DeepSeek：
复制 `.env.example` 为 `.env`，设置 `LLM_ENABLED=true`、`LLM_API_KEY=...`（key 不提交、不打印）。

容器化（可选）：`docker compose up -d --build`（默认 8001 + memory 总线 + SQLite；Redis/MySQL 用
`--profile redis` / `--profile mysql`），详见 `deploy/README.md`。本次交付所在机器 Docker daemon
未运行，镜像与编排未实测，运行前请自行验证。

## 演示怎么玩

`GET /demo` 提供单文件演示页：

1. 选择 4 个场景（normal / blink / yawn / head_down）回放，查看 EAR/MAR/PERCLOS/闭眼毫秒曲线与逐帧判级；
2. 一键注入高危/中危/低危事件，查看处置分支、倒计时、通知次数；
3. 对 WAITING 事件回复「已休息 / 继续驾驶」，或等待 30s 观察超时升级；
4. 生成行程报告，查看结构化统计、数字校验与证据事件；
5. 在聊天框提问（数据类走工具、知识类带来源）。

## 主要 API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/events` | 上报疲劳事件（幂等、迟到补偿、判级、处置） |
| POST | `/events/{id}/reply` | 司机回复：`resting` / `continue` |
| GET | `/events`、`/events/{id}` | 事件查询 |
| GET | `/trips/{id}/events` | 行程事件列表 |
| POST/GET | `/trips/{id}/report` | 生成/读取行程报告（含数字校验与证据） |
| GET | `/features/replay?scenario=&limit=` | 4 场景逐帧特征回放 |
| POST | `/chat` | 工具/知识/混合路由的问答（带工具轨迹与来源） |
| GET | `/tools` | 8 个工具清单（三段式描述 + 参数 schema） |
| POST | `/tools/{name}/invoke` | 直接调用工具（演示/联调） |
| GET | `/evaluation/summary`、`/health`、`/demo` | 评测汇总 / 健康 / 演示页 |

接口细节、错误码与示例见 [docs/02-api.md](docs/02-api.md)。

## 评测

```powershell
& ".\.venv\Scripts\python.exe" scripts\run_eval.py --mode offline    # 无需 key，必跑
$env:LLM_ENABLED="true"
& ".\.venv\Scripts\python.exe" scripts\run_eval.py --mode deepseek   # 真实 function calling
```

50 条 golden set（tool_selection 20 / param_fill 10 / report_accuracy 5 /
duplicate_disturbance 5 / timeout_escalation 5 / latency 5），真实运行结果：

| 模式 | 工具选择 | 参数填充 | 报告数字 | 重复打扰率 | 超时升级 | /events P95 |
| --- | --- | --- | --- | --- | --- | --- |
| offline | 100.0% | 100.0% | 100.0% | 0.0 | 100.0% | 10.27 ms |
| deepseek | 100.0% | 100.0% | 100.0% | 0.0 | 100.0% | 11.31 ms |

deepseek 模式真实调用 102 次、0 错误、prompt/completion token = 86183/8609、平均 791.3ms。
逐条明细与迭代历史（含 run1 45%/30% → run2 80%/90% 的真实失败记录）见
[eval/report.md](eval/report.md) 与 [docs/04-eval.md](docs/04-eval.md)。
**注意**：deepseek 指标是在同一份 golden set 上迭代提示词后取得的装配验证，不是留出集泛化评测。

单元测试：`134 passed`（`& ".\.venv\Scripts\python.exe" -m pytest -q`）。

## 目录结构

```
fatigue-agent/
├─ app/
│  ├─ main.py / config.py / schemas.py / db.py / models.py / utils.py
│  ├─ features.py                 # EAR/MAR/PERCLOS/闭眼/哈欠/头姿/1€/IoU
│  ├─ vision/                     # landmarks(Replay/Synthetic/MediaPipe) + extractor
│  ├─ risk/                       # rules_engine(YAML 解释器) + escalation(冷却)
│  ├─ graph/                      # LangGraph 双图：disposal / timeout / state
│  ├─ tools/                      # registry(权限/幂等/审计) + impl(8 工具) + llm_router
│  ├─ services/                   # event/bus/scheduler/report/rag/chat
│  ├─ api/routes.py / demo_html.py
│  └─ data/fixtures/*.npz         # 确定性合成关键点（4 场景 × 300 帧）
├─ config/
│  ├─ risk_rules.yaml             # 判级决策表（阈值/上下文修正/冷却/超时/评分权重）
│  ├─ tool_manifest.json          # 8 工具三段式描述 + 参数 schema
│  ├─ service_areas.json          # 演示服务区静态数据
│  └─ knowledge/fatigue_basics.jsonl  # 32 条知识（8 类）
├─ scripts/                       # gen_fixtures / demo_replay / extract_features / run_eval
├─ eval/                          # golden_set.jsonl + results + report.md + archive
├─ tests/                         # 134 个 pytest 用例
├─ docs/                          # 00-contract / 02-api / 03-features / 04-eval / 05-verification
├─ requirements*.txt / pytest.ini / .env.example / .gitignore
├─ setup-deps.ps1 / start.ps1 / install-deps.bat
└─ deploy/                        # 可选部署说明（Redis/MySQL 可选路径）
```

## 文档

- [docs/02-api.md](docs/02-api.md)：API 契约、错误码、示例响应
- [docs/03-features.md](docs/03-features.md)：特征公式/索引/标定/合成数据/上游事实对照（含左右眼命名说明）
- [docs/04-eval.md](docs/04-eval.md)：评测方法、真实指标、失败分析与局限
- [docs/05-verification.md](docs/05-verification.md)：命令与真实输出记录
- [docs/00-contract.md](docs/00-contract.md)：项目契约（唯一事实源）

## 诚实边界

- 本项目**不包含模型训练环节**，不声称论文级检测精度；没有用 NTHU-DDD/YawDD 等真实视频评测，
  特征回放使用**确定性合成关键点**验证公式、时间窗与判级链路，不能外推为真实驾驶员检出率。
- 上游仅用于事实对照（其闭眼判据/回传字符串/命名差异），本项目是重建而非移植。
- MediaPipe 真实视频链路未在本机实测（可选依赖未安装）；回放/合成链路不依赖它。
- Redis 事件总线、MySQL 存储为可选路径（代码支持、失败自动降级），本次交付默认且实测为
  memory + SQLite。
- 报告中的数字校验保证「叙事数字来自统计」，不保证「统计等于真实物理量」。
- LLM 只负责工具选择/措辞/叙事，所有数值来自 SQL 查询与确定性计算；调用失败回退规则与模板。
