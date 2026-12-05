"""LangGraph 处置状态定义（只放类型，不放业务，避免循环依赖）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any, TypedDict


class DisposalState(TypedDict, total=False):
    """处置图状态：db 为 SQLAlchemy Session（仅内存执行，不落检查点）。"""

    db: Any
    event: Any
    event_id: str
    vin: str
    trip_id: str | None
    timestamp: datetime
    risk_level: str
    risk_score: int
    reasons: list[str]
    features: dict[str, Any]
    context: dict[str, Any]
    branch: str
    status: str
    deadline: str | None
    deadline_utc: datetime | None
    escalated_at: datetime | None
    notify_count: int
    suppressed: bool
    escalated: bool
    actions: list[dict[str, Any]]


class TimeoutState(TypedDict, total=False):
    """超时升级图状态。"""

    db: Any
    event_id: str
    disposal_id: int
    due: bool
    escalated: bool
    actions: list[dict[str, Any]]
