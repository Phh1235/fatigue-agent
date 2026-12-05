# 04 · 评测报告（真实指标）

> 完整逐条明细见自动生成的 [eval/report.md](../eval/report.md) 与原始结果 `eval/results/*.json`；
> 本文件说明评测方法、真实指标与局限。所有数字均来自真实命令执行，未做人工修饰。

## 1. 评测目标

评测要回答的不是「疲劳检测有多准」（没有真实道路视频，见第 6 节），而是：

1. 工具选择：用户的一句话是否被路由到正确的工具（8 个工具、易混对、复合问题）；
2. 参数填充：工具参数是否符合业务约定（半径、设施、天数、level、reason、trip_id）；
3. 报告数字：LLM 叙事的每个数字是否能在 SQL 统计中找到（拦截编造数字）；
4. 重复打扰：重复事件/冷却窗口内是否会被重复推送；
5. 超时升级：WAITING 超时后是否只升级一次、通知次数是否为 1；
6. 延迟：`POST /events` 端到端 P95 是否 < 1.5s。

## 2. golden set

`eval/golden_set.jsonl` 共 50 条，逐行为 JSON：

```json
{"id": "ts-03", "category": "tool_selection", "message": "这辆车最近的疲劳驾驶记录",
 "vin": "LSV..."} 
```

分类配额（与契约一致）：

| 分类 | 条数 | 说明 |
| --- | --- | --- |
| tool_selection | 20 | 覆盖 8 工具中的 7 个对话可选题、易混对、复合问题；`save_disposal_record` 由处置状态机内部调用，不参与对话选择 |
| param_fill | 10 | 半径/设施/天数/level/reason/trip_id/vin 注入 |
| report_accuracy | 5 | 造 3–4 个事件后生成报告，要求 `numberCheck.passed` 且证据事件数一致 |
| duplicate_disturbance | 5 | 重复 eventId、冷却抑制、高危不重复升级、迟到事件 |
| timeout_escalation | 5 | WAITING 超时升级恰一次、continue 后升级、通知次数 |
| latency | 5 | 每类 10 次 `POST /events`，共 50 个样本 |

## 3. 运行方式

```powershell
# 离线模式（默认；不需要 API key，可直接复现）
& ".\.venv\Scripts\python.exe" scripts\run_eval.py --mode offline

# DeepSeek 模式（真实 function calling；需要 .env 中 LLM_ENABLED=true 且配置 LLM_API_KEY）
$env:LLM_ENABLED="true"
& ".\.venv\Scripts\python.exe" scripts\run_eval.py --mode deepseek

# 只根据已有结果重新生成 eval/report.md
& ".\.venv\Scripts\python.exe" scripts\run_eval.py --mode report
```

实现方式：脚本在项目内手工创建临时 SQLite 库（`.eval-tmp/run-<uuid>/eval.db`），用
`fastapi.testclient.TestClient` 启动**真实应用**（真实 lifespan、真实路由、真实 LangGraph、
真实 APScheduler 扫描逻辑），通过真实 HTTP 语义调用所有端点，不 mock 业务层。

## 4. 真实结果

运行环境：Windows 11 + PowerShell 7，Python 3.12.14，FastAPI + SQLite（临时库），
LLM = `deepseek-chat`（真实 API）。

| 模式 | 工具选择 | 参数填充 | 报告数字 | 重复打扰率 | 超时升级 | /events P95 | LLM 调用 | token（prompt/completion） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| offline | 100.0% | 100.0% | 100.0% | 0.0 | 100.0% | 10.27 ms | 0 | - |
| deepseek | 100.0% | 100.0% | 100.0% | 0.0 | 100.0% | 11.31 ms | 102 | 86183 / 8609 |

deepseek 模式附加真实指标：LLM 错误 0 次，平均单次调用 791.3 ms，共 102 次调用，
总耗时约 82.4 s（含 50 条用例的完整链路）。

延迟明细（50 个 `POST /events` 样本，经 ASGI TestClient）：

- offline：P50 = 9.51 ms，P95 = 10.27 ms，max = 10.33 ms；
- deepseek：P50 = 10.06 ms，P95 = 11.31 ms，max = 12.48 ms。

> 注意：该延迟是应用内端到端耗时（含 DB 写入/判级/状态机/工具审计），**不含**公网网络往返；
> 本机 uvicorn 实际进程下 `/events` 实测也在 20–40ms 量级（见 docs/05-verification.md）。

## 5. 迭代历史（保留真实失败分析）

| 轮次 | 工具选择 | 参数填充 | 主要失败模式 | 修复 |
| --- | --- | --- | --- | --- |
| run1 | 45.0% | 30.0% | 写操作（提醒/通知/报告）被选成 `query_trip_context`；复合问题只选 1 个工具；缺 `radius_km` | 重写工具选择 system prompt（多工具规则、写工具映射、参数习惯、40 tool 描述三段式） |
| run2 | 80.0% | 90.0% | 复合问题仍漏工具：历史+当前、服务区+当前、生成报告+提醒休息、报告+历史；`dd-01` 语义未对齐 | 加入 few-shot 示例与更细的复合问题规则；`dd-01` 通过条件统一为「duplicate=true 且额外推送=0」 |
| run3 | 100.0% | 100.0% | 无 | 参数缺省时用规则规划的同名工具参数补齐（只补空值、不覆盖模型输出） |

历史原始结果保存在 `eval/archive/deepseek-run1.json`、`eval/archive/deepseek-run2.json`。
失败项没有被删除或改写，run1/run2 的失败明细可见对应存档。

## 6. 诚实边界与局限

- **不是疲劳检测精度评测**：本项目没有使用 NTHU-DDD、YawDD 等真实视频或公开数据集，
  也没有训练任何模型；`/features/replay` 使用的是确定性合成关键点 fixtures。
  合成数据只能证明特征公式、时间窗、判级链路与处置状态机按契约工作，不能外推为真实驾驶员
  的检出率/误报率。
- **deepseek 指标是在同一份 golden set 上迭代提示词的结果**：few-shot 示例与 golden set
  的提问模式高度相关，因此 100% 应理解为「系统装配与提示词在既定用例集上的验证」，
  而不是「对未知问题的泛化能力」。留出集评测需要另外构造一批未参与提示词调优的用例，
  当前未做。
- **参数填充的兜底**：deepseek 模式下若模型漏填参数，会用规则规划的同名工具参数补齐
  （例如 `radius_km=30`）。这保证了业务流程不会因缺参失败，但报告中未逐条区分来源，
  评估「模型自身参数正确率」时需扣除该因素。
- **延迟是应用内延迟**：经 ASGI TestClient 测得，不含公网网络；P95 目标 1.5s 是工程目标，
  不是 SLA 承诺。
- **报告数字准确率**的定义是「叙事中出现的每个数字都能在 SQL 统计集合中找到（容忍格式变体）」，
  不是「数字等于真实物理量」；它用于拦截 LLM 编造数字。
- 评测全程 offline 可复现；deepseek 结果受模型版本/随机性影响，重跑可能有小幅差异。
