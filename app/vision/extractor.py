"""FeatureExtractor 的编排层：把关键点来源逐帧转成 FeatureFrame 序列，并汇总场景统计。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.features import FeatureExtractor, FeatureFrame
from app.vision.landmarks import (
    LandmarkSource,
    ReplayLandmarkSource,
    SyntheticLandmarkSource,
)

SCENARIOS = ("normal", "blink", "yawn", "head_down")


def _default_fixture_dir() -> Path:
    from app.config import get_settings

    return Path(get_settings().fixture_dir)


def fixture_path(scenario: str, fixture_dir: str | Path | None = None) -> Path:
    base = Path(fixture_dir) if fixture_dir is not None else _default_fixture_dir()
    return base / f"{scenario}.npz"


def resolve_source(scenario: str, fixture_dir: str | Path | None = None) -> LandmarkSource:
    """优先回放已有 npz；不存在时用确定性合成生成器兜底（保证演示不依赖文件）。"""
    path = fixture_path(scenario, fixture_dir)
    if path.exists():
        return ReplayLandmarkSource(path)
    if scenario not in SCENARIOS:
        raise ValueError(f"未知场景：{scenario}")
    return SyntheticLandmarkSource(scenario)


def extract_frames(
    scenario: str,
    limit: int | None = None,
    fixture_dir: str | Path | None = None,
    calibrate: bool = False,
) -> list[FeatureFrame]:
    source = resolve_source(scenario, fixture_dir)
    extractor = FeatureExtractor(calibrate=calibrate)
    frames: list[FeatureFrame] = []
    for i, (landmarks, timestamp_ms, bbox) in enumerate(source):
        if limit is not None and i >= int(limit):
            break
        frames.append(extractor.process_frame(landmarks, timestamp_ms, bbox))
    extractor.finalize()
    return frames


def summarize_frames(frames: list[FeatureFrame]) -> dict[str, Any]:
    """场景级汇总：供 /features/replay 与文档/评测引用。"""
    if not frames:
        return {
            "frames": 0,
            "durationMs": 0,
            "maxPerclos30s": 0.0,
            "maxPerclos60s": 0.0,
            "maxClosedDurationMs": 0,
            "maxYawnCount60s": 0,
            "maxMar": 0.0,
            "maxPitch": 0.0,
            "faces": 0,
        }
    pitches = [f.headPose["pitch"] for f in frames if f.headPose is not None]
    return {
        "frames": len(frames),
        "durationMs": int(frames[-1].timestampMs - frames[0].timestampMs),
        "maxPerclos30s": round(max(f.perclos30s for f in frames), 4),
        "maxPerclos60s": round(max(f.perclos60s for f in frames), 4),
        "maxClosedDurationMs": int(max(f.closedDurationMs for f in frames)),
        "maxYawnCount60s": int(max(f.yawnCount60s for f in frames)),
        "maxMar": round(max(f.mar for f in frames), 4),
        "maxPitch": round(max(pitches), 2) if pitches else 0.0,
        "faces": sum(1 for f in frames if not f.dropped),
    }


def replay_scenario(
    scenario: str,
    limit: int | None = None,
    fixture_dir: str | Path | None = None,
    calibrate: bool = False,
) -> dict[str, Any]:
    """/features/replay 的业务实现：返回逐帧特征 + 场景汇总。"""
    frames = extract_frames(scenario, limit=limit, fixture_dir=fixture_dir, calibrate=calibrate)
    return {
        "scenario": scenario,
        "frames": [f.to_dict() for f in frames],
        "summary": summarize_frames(frames),
    }
