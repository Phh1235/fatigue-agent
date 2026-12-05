"""通用工具：时间与时区归一化。

数据库统一存 UTC naive datetime（SQLite 默认不带时区），对外输出带 +08:00/本地时区偏移，
避免「同一事件时间在 SQLite/MySQL 上比较结果不同」。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

UTC = timezone.utc
# 本机演示按东八区输出；服务器部署可换 PRODUCT_TZ 环境变量（见 config）。
LOCAL_TZ = timezone(timedelta(hours=8), "Asia/Shanghai")


def utc_now() -> datetime:
    """当前 UTC 时间（aware）。"""
    return datetime.now(tz=UTC)


def to_utc_naive(dt: datetime) -> datetime:
    """aware datetime → UTC naive（DB 存储格式）。无时区按 UTC 处理。"""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=None)
    return dt.astimezone(UTC).replace(tzinfo=None)


def naive_to_local(dt_utc_naive: datetime) -> datetime:
    """DB 的 UTC naive → 本地 aware。"""
    return dt_utc_naive.replace(tzinfo=UTC).astimezone(LOCAL_TZ)


def iso_local(dt_utc_naive: datetime | None) -> str | None:
    """DB 时间 → 带时区 ISO 字符串，如 2026-12-05T10:32:45+08:00。"""
    if dt_utc_naive is None:
        return None
    return naive_to_local(dt_utc_naive).isoformat(timespec="seconds")


def parse_local_hour(local_time: str) -> int:
    """`"22:05"` → 22。"""
    return int(str(local_time).split(":", 1)[0])


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def round2(value: float) -> float:
    return round(float(value) + 0.0, 2)
