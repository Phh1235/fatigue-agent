# 驾驶疲劳风险处置 Agent 评测报告

> 本文件由 `scripts/run_eval.py` 根据真实运行结果自动生成；数字全部来自实际执行，未做人工修饰。

## 1. 运行环境与方式

- 应用：FastAPI + SQLAlchemy（SQLite 临时库）+ LangGraph 双图 + APScheduler，经 `TestClient` 启动真实 lifespan。
- golden_set：`eval/golden_set.jsonl`，50 条（tool_selection 20 / param_fill 10 / report_accuracy 5 / duplicate_disturbance 5 / timeout_escalation 5 / latency 5）。
- offline 模式：`LLM_ENABLED=false`，全链路规则路由 + 模板报告；deepseek 模式：真实调用 DeepSeek `deepseek-chat` function calling。

## 2. 指标总览

| 模式 | 工具选择准确率 | 参数正确率 | 报告数字准确率 | 重复打扰率 | 超时升级成功率 | /events P95 | LLM 调用 | token（prompt/completion） |
|---|---|---|---|---|---|---|---|---|
| deepseek | 100.0% | 100.0% | 100.0% | 0.0 | 100.0% | 11.31 ms | 102 | 86183/8609 |
| offline | 100.0% | 100.0% | 100.0% | 0.0 | 100.0% | 11.3 ms | 0 | - |

## 3. 分类明细

### 模式：deepseek（2026-12-05T09:29:47+08:00，耗时 82.41s）

- tool_selection：20/20 通过
- param_fill：10/10 通过
- report_accuracy：5/5 通过（numberCheck 全部通过即计一分）
- duplicate_disturbance：5/5 通过，重复打扰次数 0/5 次尝试
- timeout_escalation：5/5 通过
- latency：50 个 /events 请求，P50=10.06ms，P95=11.31ms，最大 12.48ms
- LLM：调用 102 次，错误 0 次，平均耗时 791.3ms，prompt/completion token = 86183/8609

### 模式：offline（2026-12-05T09:35:21+08:00，耗时 1.4s）

- tool_selection：20/20 通过
- param_fill：10/10 通过
- report_accuracy：5/5 通过（numberCheck 全部通过即计一分）
- duplicate_disturbance：5/5 通过，重复打扰次数 0/5 次尝试
- timeout_escalation：5/5 通过
- latency：50 个 /events 请求，P50=10.09ms，P95=11.3ms，最大 12.59ms

## 4. 失败分析

- **deepseek**：所有分类均无失败用例。
- **offline**：所有分类均无失败用例。

## 5. 迭代历史（真实运行，未抹除）

| 轮次 | 模式 | 工具选择 | 参数填充 | 报告数字 | 重复打扰 | 超时升级 | 说明 |
|---|---|---|---|---|---|---|---|
| run1 | deepseek | 45.0% | 30.0% | 100.0% | 0.0 | 100.0% | 初版提示词：写操作常被选成 query_trip_context；参数缺 radius_km |
| run2 | deepseek | 80.0% | 90.0% | 100.0% | 0.0 | 100.0% | 加入多工具规则/参数习惯后明显改善；复合问题仍漏工具、dd-01 语义未对齐 |
| run3 | deepseek | 100.0% | 100.0% | 100.0% | 0.0 | 100.0% | 加入 few-shot 示例 + 参数缺省补齐；dd-01 通过条件统一为 duplicate=true 且额外推送=0 |

- 历史原始结果存档：`eval/archive/deepseek-run1.json`、`eval/archive/deepseek-run2.json`（数字与当时运行一致）。
- 提示词中引用了工具选择/参数填充类的示例（few-shot），因此 deepseek 模式的指标是在同一份 golden_set 上迭代提示词后取得的，应理解为「装配验证」而非「留出集泛化评测」。

## 6. 诚实边界

- 本评测只见证「给定输入下，系统的行为符合确定性契约」：工具选择/参数填充/报告数字校验/冷却与超时升级。
- 未使用真实道路视频或公开数据集（NTHU-DDD 等）评估检测精度；特征回放使用合成关键点 fixtures，不能外推为真实精度。
- 报告数字准确率的含义是「叙事中出现的每个数字都能在 SQL 统计结果中找到」，不是「每个数字都等于真实物理量」。
- deepseek 模式的准确率受模型随机性与提示词影响；调用失败会自动回退规则，结果中已记录真实 token 与失败原因。
- 参数填充在 deepseek 模式下允许用规则规划的同名工具参数补齐缺省值（只补空、不覆盖模型给出的参数），报告中未单独区分该来源。
