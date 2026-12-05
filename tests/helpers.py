"""测试用事件/特征构造器（与契约 §3 schema 对齐）。"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

from app.utils import iso_local, utc_now

VIN = "LSVFA49J8N2123456"
VIN2 = "LSVFA49J8N2654321"
FIXTURE_DIR = Path(__file__).resolve().parent.parent / "data" / "fixtures"

FEATURES = {
    "high": {
        "ear": 0.11,
        "earLeft": 0.10,
        "earRight": 0.12,
        "mar": 0.32,
        "perclos30s": 0.62,
        "perclos60s": 0.36,
        "closedDurationMs": 4200,
        "yawnCount60s": 1,
        "headPose": {"pitch": 6.5, "yaw": 2.0, "roll": -1.5},
        "gazeOffset": 0.12,
    },
    "medium": {
        "ear": 0.25,
        "earLeft": 0.24,
        "earRight": 0.26,
        "mar": 0.30,
        "perclos30s": 0.36,
        "perclos60s": 0.20,
        "closedDurationMs": 700,
        "yawnCount60s": 1,
        "headPose": {"pitch": 2.0, "yaw": 0.5, "roll": 0.2},
        "gazeOffset": 0.05,
    },
    "low": {
        "ear": 0.29,
        "earLeft": 0.28,
        "earRight": 0.30,
        "mar": 0.22,
        "perclos30s": 0.05,
        "perclos60s": 0.03,
        "closedDurationMs": 200,
        "yawnCount60s": 0,
        "headPose": {"pitch": 1.5, "yaw": 0.5, "roll": 0.2},
        "gazeOffset": 0.04,
    },
}

CONTEXT = {
    "speedKph": 100,
    "continuousDriveMin": 150,
    "localTime": "12:00",
    "roadType": "highway",
    "weather": "clear",
}


def make_event(
    level: str = "high",
    *,
    vin: str = VIN,
    offset_seconds: float = 0.0,
    event_id: str | None = None,
    features: dict | None = None,
    context: dict | None = None,
    timestamp: str | None = None,
) -> dict:
    if level not in FEATURES:
        raise ValueError(f"未知等级 {level}")
    ts = timestamp or iso_local(utc_now() + timedelta(seconds=offset_seconds))
    feats = dict(FEATURES[level])
    if features:
        feats.update(features)
    ctx = dict(CONTEXT)
    if context:
        ctx.update(context)
    return {
        "eventId": event_id or f"EV-{level}-{abs(hash((vin, ts, level))) % 10_000_000:07d}",
        "vin": vin,
        "timestamp": ts,
        "features": feats,
        "context": ctx,
    }


def load_fixture(scenario: str) -> dict:
    path = FIXTURE_DIR / f"{scenario}.npz"
    import numpy as np

    with np.load(path) as data:
        return {
            "landmarks": data["landmarks"],
            "timestamps_ms": data["timestamps_ms"],
            "face_bbox": data["face_bbox"],
        }


def dump_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)
