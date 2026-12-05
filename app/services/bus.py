"""事件总线：默认 memory（进程内直调）；EVENT_BUS=redis 时走 Redis Stream 消费组。

说明：事件受理主链路始终是同步处理（保证 HTTP 响应里带判级/处置结果），
总线用于「事件已处理 / 处置变更 / 迟到补偿」等旁路通知，memory 模式直调回调。
"""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from typing import Any, Callable

from app.config import get_settings

logger = logging.getLogger(__name__)

TOPIC_EVENT_PROCESSED = "fatigue.events.processed"
TOPIC_DISPOSAL_CHANGED = "fatigue.disposal.changed"
TOPIC_LATE_COMPENSATED = "fatigue.late.compensated"

Handler = Callable[[str, dict[str, Any]], None]


class EventBus:
    mode = "memory"

    def publish(self, topic: str, payload: dict[str, Any]) -> None:  # pragma: no cover - 接口
        raise NotImplementedError

    def subscribe(self, topic: str, handler: Handler) -> None:  # pragma: no cover - 接口
        raise NotImplementedError

    def history(self, topic: str | None = None) -> list[dict[str, Any]]:
        return []

    def health(self) -> dict[str, Any]:
        return {"mode": self.mode, "ok": True}

    def close(self) -> None:
        pass


class MemoryEventBus(EventBus):
    mode = "memory"

    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = {}
        self._history: deque[dict[str, Any]] = deque(maxlen=500)
        self._lock = threading.Lock()

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._history.append({"topic": topic, "payload": payload})
            handlers = list(self._handlers.get(topic, [])) + list(self._handlers.get("*", []))
        for handler in handlers:
            try:
                handler(topic, payload)
            except Exception:  # noqa: BLE001 - 旁路通知失败不影响主链路
                logger.exception("memory 总线回调失败 topic=%s", topic)

    def subscribe(self, topic: str, handler: Handler) -> None:
        with self._lock:
            self._handlers.setdefault(topic, []).append(handler)

    def history(self, topic: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._history)
        return [item for item in items if topic is None or item["topic"] == topic]


class RedisEventBus(EventBus):
    """Redis Stream + 消费组；不可用时由 get_bus 自动降级为 memory。"""

    mode = "redis"

    def __init__(self, url: str) -> None:
        import redis  # 延迟导入：未用 redis 时不需要服务

        self._redis = redis.Redis.from_url(url, decode_responses=True)
        self._handlers: dict[str, list[Handler]] = {}
        self._stream = "fatigue:events"
        self._group = "fatigue-consumers"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        self._redis.xadd(self._stream, {"topic": topic, "payload": json.dumps(payload, ensure_ascii=False)})

    def subscribe(self, topic: str, handler: Handler) -> None:
        self._handlers.setdefault(topic, []).append(handler)

    def start_consumer(self) -> None:
        try:
            self._redis.xgroup_create(self._stream, self._group, id="0", mkstream=True)
        except Exception:  # noqa: BLE001 - 消费组已存在
            pass
        self._thread = threading.Thread(target=self._consume, name="redis-eventbus", daemon=True)
        self._thread.start()

    def _consume(self) -> None:
        while not self._stop.is_set():
            try:
                entries = self._redis.xreadgroup(
                    self._group, "worker-1", {self._stream: ">"}, count=10, block=500
                )
            except Exception:  # noqa: BLE001 - redis 抖动继续重试
                self._stop.wait(1.0)
                continue
            for _stream, items in entries:
                for entry_id, fields in items:
                    topic = fields.get("topic", "")
                    try:
                        payload = json.loads(fields.get("payload") or "{}")
                    except json.JSONDecodeError:
                        payload = {}
                    for handler in self._handlers.get(topic, []) + self._handlers.get("*", []):
                        try:
                            handler(topic, payload)
                        except Exception:  # noqa: BLE001
                            logger.exception("redis 总线回调失败 topic=%s", topic)
                    self._redis.xack(self._stream, self._group, entry_id)

    def health(self) -> dict[str, Any]:
        try:
            return {"mode": "redis", "ok": bool(self._redis.ping())}
        except Exception as exc:  # noqa: BLE001
            return {"mode": "redis", "ok": False, "error": str(exc)}

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


_bus: EventBus | None = None


def get_bus() -> EventBus:
    global _bus
    if _bus is not None:
        return _bus
    settings = get_settings()
    if settings.event_bus.lower() == "redis" and settings.redis_url:
        try:
            bus = RedisEventBus(settings.redis_url)
            if bus.health().get("ok"):
                bus.start_consumer()
                _bus = bus
                logger.info("事件总线使用 Redis Stream：%s", settings.redis_url)
            else:
                logger.warning("Redis 不可用，降级 memory 总线")
                _bus = MemoryEventBus()
        except Exception:  # noqa: BLE001
            logger.warning("Redis 初始化失败，降级 memory 总线", exc_info=True)
            _bus = MemoryEventBus()
    else:
        _bus = MemoryEventBus()
    return _bus


def reset_bus() -> None:
    global _bus
    if _bus is not None:
        _bus.close()
    _bus = None
