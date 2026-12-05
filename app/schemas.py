"""Pydantic 模型：事件 / 回复 / 聊天 / 工具 / 报告。

严格校验：`extra="forbid"`，越界字段 422。字段范围严格按契约 §3。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

VIN_PATTERN = r"^[A-Za-z0-9]{17}$"
EVENT_ID_PATTERN = r"^[A-Za-z0-9_\-:.]{3,64}$"
LOCAL_TIME_PATTERN = r"^([01]\d|2[0-3]):[0-5]\d$"
TRIP_ID_PATTERN = r"^[A-Za-z0-9_\-]{1,64}$"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class HeadPose(StrictModel):
    pitch: float = Field(ge=-90, le=90, description="头部俯仰角，向下为正（度）")
    yaw: float = Field(ge=-90, le=90, description="头部左右偏航角（度）")
    roll: float = Field(ge=-90, le=90, description="头部滚转角（度）")


class FeaturePayload(StrictModel):
    ear: float = Field(ge=0, le=1, description="双眼 EAR 平均值")
    earLeft: float = Field(ge=0, le=1, description="左眼 EAR（索引 362 组）")
    earRight: float = Field(ge=0, le=1, description="右眼 EAR（索引 33 组）")
    mar: float = Field(ge=0, le=1, description="嘴部纵横比（契约 §7 归一化公式）")
    perclos30s: float = Field(ge=0, le=1)
    perclos60s: float = Field(ge=0, le=1)
    closedDurationMs: int = Field(ge=0, le=60000)
    yawnCount60s: int = Field(ge=0, le=100)
    headPose: HeadPose | None = None
    gazeOffset: float | None = Field(default=None, ge=-1, le=1)


class EventContext(StrictModel):
    speedKph: float = Field(ge=0, le=240)
    continuousDriveMin: int = Field(ge=0, le=1440)
    localTime: str = Field(pattern=LOCAL_TIME_PATTERN, examples=["10:32"])
    roadType: Literal["highway", "urban", "rural", "unknown"] = "unknown"
    weather: Literal["clear", "rain", "snow", "fog", "unknown"] = "unknown"


class EventIn(StrictModel):
    eventId: str = Field(pattern=EVENT_ID_PATTERN, examples=["evt_20261205_0001"])
    vin: str = Field(pattern=VIN_PATTERN, examples=["LNB81332966664012"])
    tripId: str | None = Field(default=None, pattern=TRIP_ID_PATTERN)
    timestamp: datetime
    features: FeaturePayload
    context: EventContext

    @field_validator("timestamp")
    @classmethod
    def _must_have_tz(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise ValueError("timestamp 必须带时区，例如 2026-12-05T10:32:15.200+08:00")
        return value


class ReplyIn(StrictModel):
    reply: Literal["resting", "continue"]


class ChatIn(StrictModel):
    message: str = Field(min_length=1, max_length=500)
    vin: str | None = Field(default=None, pattern=VIN_PATTERN)
    tripId: str | None = Field(default=None, pattern=TRIP_ID_PATTERN)
    sessionId: str | None = Field(default=None, max_length=64)


class ToolCallIn(StrictModel):
    """直接调用工具（联调/演示用，业务主链路仍由状态机驱动）。"""

    name: str | None = Field(default=None, min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)
    eventId: str | None = None
    vin: str | None = Field(default=None, pattern=VIN_PATTERN)
    branch: Literal["silent", "advise_rest", "escalate"] | None = None


class DispositionOut(BaseModel):
    branch: str
    status: str
    deadline: str | None = None
    alerted: bool = False
    suppressed: bool = False
    escalatedAt: str | None = None
    notifyCount: int = 0


class EventAcceptedOut(BaseModel):
    eventId: str
    tripId: str | None = None
    riskLevel: str
    riskScore: int
    reasons: list[str]
    disposition: DispositionOut
    duplicate: bool = False
    late: bool = False


class ReplyOut(BaseModel):
    eventId: str
    reply: str
    status: str
    deadline: str | None = None


class ToolInfoOut(BaseModel):
    name: str
    description: str
    usage: str
    notUsage: str
    readOnly: bool
    idempotent: bool
    allowedBranches: list[str]
    paramsSchema: dict[str, Any]
    requires: list[str]


class ChatOut(BaseModel):
    reply: str
    intent: str
    toolCalls: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    sessionId: str
    usedLlm: bool = False
    intentMethod: str = "rule"
    planMethod: str = "rule"
    latencyMs: float = 0.0


class ReportOut(BaseModel):
    reportId: str
    tripId: str
    stats: dict[str, Any]
    narrative: str
    numberCheck: dict[str, Any]
    evidence: dict[str, Any]
    generatedAt: str | None = None
