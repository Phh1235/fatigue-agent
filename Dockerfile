# 驾驶疲劳风险处置 Agent —— 运行时镜像（单机演示形态）
#
# 构建：docker build -t fatigue-agent:1.0.0 .
# 运行：docker run --rm -p 8001:8001 -e LLM_ENABLED=false fatigue-agent:1.0.0
# 说明：默认 memory 事件总线 + SQLite（挂载 ./data），不依赖 Redis/MySQL；
#       Redis / MySQL 为可选生产化路径，见 docker-compose.yml 与 deploy/README.md。
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_HOST=0.0.0.0 \
    APP_PORT=8001 \
    DATABASE_URL=sqlite:////app/data/fatigue.db \
    EVENT_BUS=memory \
    SCHEDULER_ENABLED=true

WORKDIR /app

# 依赖层单独缓存
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# 运行所需文件（app/config/data/scripts 是运行与回放必需；tests/eval 可选）
COPY app ./app
COPY config ./config
COPY data ./data
COPY scripts ./scripts
COPY pytest.ini ./pytest.ini

RUN mkdir -p /app/data && chown -R 10001:10001 /app
USER 10001

EXPOSE 8001

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3).status == 200 else 1)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
