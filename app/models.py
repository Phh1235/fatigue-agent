"""数据模型：events / disposals / trip_reports / late_events / tool_audit。

约定：所有时间列存 UTC naive（见 app/utils.py），JSON 列用 Text 存（MySQL/SQLite 通用）。
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.utils import utc_now


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (UniqueConstraint("vin", "ts", name="uq_events_vin_ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    vin: Mapped[str] = mapped_column(String(32), index=True)
    trip_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    ts: Mapped[datetime] = mapped_column(DateTime, index=True)
    features_json: Mapped[str] = mapped_column(Text, default="{}")
    context_json: Mapped[str] = mapped_column(Text, default="{}")
    risk_level: Mapped[str] = mapped_column(String(16), default="low", index=True)
    risk_score: Mapped[int] = mapped_column(Integer, default=0)
    reasons_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    @property
    def features(self) -> dict[str, Any]:
        return json.loads(self.features_json or "{}")

    @property
    def context(self) -> dict[str, Any]:
        return json.loads(self.context_json or "{}")

    @property
    def reasons(self) -> list[str]:
        return json.loads(self.reasons_json or "[]")

    def to_dict(self) -> dict[str, Any]:
        from app.utils import iso_local

        return {
            "id": self.id,
            "eventId": self.event_id,
            "vin": self.vin,
            "tripId": self.trip_id,
            "timestamp": iso_local(self.ts),
            "features": self.features,
            "context": self.context,
            "riskLevel": self.risk_level,
            "riskScore": self.risk_score,
            "reasons": self.reasons,
            "createdAt": iso_local(self.created_at),
        }


class Disposal(Base):
    __tablename__ = "disposals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    branch: Mapped[str] = mapped_column(String(16), default="silent")
    status: Mapped[str] = mapped_column(String(16), default="SILENT", index=True)
    actions_json: Mapped[str] = mapped_column(Text, default="[]")
    deadline: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    escalated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    notify_count: Mapped[int] = mapped_column(Integer, default=0)
    suppressed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    @property
    def actions(self) -> list[dict[str, Any]]:
        return json.loads(self.actions_json or "[]")

    def to_dict(self) -> dict[str, Any]:
        from app.utils import iso_local

        return {
            "disposalId": self.id,
            "eventId": self.event_id,
            "branch": self.branch,
            "status": self.status,
            "actions": self.actions,
            "deadline": iso_local(self.deadline),
            "escalatedAt": iso_local(self.escalated_at),
            "notifyCount": self.notify_count,
            "suppressed": bool(self.suppressed),
        }


class TripReport(Base):
    __tablename__ = "trip_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trip_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    stats_json: Mapped[str] = mapped_column(Text, default="{}")
    narrative: Mapped[str] = mapped_column(Text, default="")
    number_check_json: Mapped[str] = mapped_column(Text, default="{}")
    evidence_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)

    @property
    def stats(self) -> dict[str, Any]:
        return json.loads(self.stats_json or "{}")

    @property
    def number_check(self) -> dict[str, Any]:
        return json.loads(self.number_check_json or "{}")

    @property
    def evidence(self) -> dict[str, Any]:
        return json.loads(self.evidence_json or "{}")

    def to_dict(self) -> dict[str, Any]:
        from app.utils import iso_local

        return {
            "reportId": f"RPT_{self.trip_id}",
            "tripId": self.trip_id,
            "stats": self.stats,
            "narrative": self.narrative,
            "numberCheck": self.number_check,
            "evidence": self.evidence,
            "generatedAt": iso_local(self.updated_at or self.created_at),
        }


class LateEvent(Base):
    __tablename__ = "late_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(64), index=True)
    arrived_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
    processed: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    note: Mapped[str] = mapped_column(String(255), default="")


class ToolAudit(Base):
    __tablename__ = "tool_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    tool_name: Mapped[str] = mapped_column(String(64), index=True)
    params_json: Mapped[str] = mapped_column(Text, default="{}")
    params_digest: Mapped[str] = mapped_column(String(128), index=True)
    branch: Mapped[str | None] = mapped_column(String(16), nullable=True)
    event_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    actor: Mapped[str] = mapped_column(String(32), default="system")
    result_ok: Mapped[bool] = mapped_column(Boolean, default=True)
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    side_effect: Mapped[str] = mapped_column(Text, default="{}")
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now, index=True)

    @property
    def ok(self) -> bool:
        return bool(self.result_ok)

    @property
    def side_effect_data(self) -> dict[str, Any]:
        return json.loads(self.side_effect or "{}")

    def to_dict(self) -> dict[str, Any]:
        from app.utils import iso_local

        return {
            "id": self.id,
            "toolName": self.tool_name,
            "paramsDigest": self.params_digest,
            "branch": self.branch,
            "eventId": self.event_id,
            "actor": self.actor,
            "ok": self.ok,
            "result": json.loads(self.result_json or "{}"),
            "sideEffect": self.side_effect_data,
            "latencyMs": round(self.latency_ms, 3),
            "createdAt": iso_local(self.created_at),
        }
