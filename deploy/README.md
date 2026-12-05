# 部署说明（可选）

本项目默认是**单机演示形态**：`uvicorn app.main:app --port 8001` + SQLite（`data/fatigue.db`）
+ 进程内事件总线（`EVENT_BUS=memory`）+ APScheduler 进程内调度。`setup-deps.ps1` /
`start.ps1` / `install-deps.bat` 已覆盖本机一键启动。

下面这些是**可选的生产化路径**，代码保留了接口，但本次交付未实测，使用前请自行验证：

## 0. 容器化（Docker Compose）

```bash
# 默认：单容器 + memory 总线 + SQLite（data/ 目录挂载），无需 Redis/MySQL
docker compose up -d --build
curl http://127.0.0.1:8001/health
# 打开 http://127.0.0.1:8001/demo

# 可选生产化依赖（未在本机端到端验证）
docker compose --profile redis up -d
docker compose --profile mysql up -d
```

- `.env`（同目录，参考 `.env.example`）会被 compose 读取；`LLM_ENABLED=true` + `LLM_API_KEY` 才调用真实模型。
- 镜像构建与 compose 文件是本次交付新增的**部署脚本**；本机 Docker daemon 未运行（CLI 可用），未执行 `docker compose up` 实测，运行前请自行验证。
- 多 worker / 多实例下 APScheduler 会重复执行超时扫描，容器部署默认单实例。

## 1. Redis 事件总线

```powershell
# .env
EVENT_BUS=redis
REDIS_URL=redis://127.0.0.1:6379/0
```

`app/services/bus.py` 中 `RedisEventBus` 使用 Redis Stream（`fatigue:events`）+ 消费组
（`fatigue-consumers`）实现发布/消费；创建失败时 `get_bus()` 会**自动降级**为内存总线，
`GET /health` 的 `eventBus` 字段会显示实际使用的模式。本机未安装/未启动 Redis，
该路径未做端到端验证。

## 2. MySQL 存储

```powershell
# .env
DATABASE_URL=mysql+pymysql://user:password@127.0.0.1:3306/fatigue?charset=utf8mb4
```

需要额外安装驱动（如 `pymysql`），并确认 `pip install -r requirements.txt` 之外手动补充。
SQLAlchemy 模型与索引（`events (vin, timestamp) UNIQUE` 等）与 SQLite 一致，但本次交付
只在 SQLite 上运行与评测。

## 3. 多进程/多实例注意事项

- 超时扫描（APScheduler）与迟到补偿是**进程内任务**，多 uvicorn worker 会重复执行；
  生产化建议改为单实例调度 + 分布式锁，或把调度器抽成独立进程。
- 当前 SQLite 单文件在多 worker 并发写入下容易锁冲突，生产环境请使用 MySQL/PostgreSQL。

## 4. 反向代理与鉴权

服务未内置鉴权（演示定位）。对外暴露前请在网关层增加 API Key / OAuth，并限制 `/demo`、
`/tools/{name}/invoke` 等联调接口。`/health` 可暴露给负载均衡探活。
