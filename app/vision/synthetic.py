"""确定性合成 468 点人脸关键点（离线回放用）。

不采集真实视频、不训练模型：用参数化人脸几何 + 欧拉旋转 + 针孔投影生成
与 MediaPipe FaceMesh 同构的 `landmarks[T,468,3]`，再由 app/features.py 逐帧
还原 EAR / MAR / PERCLOS / 头姿。生成器与特征端共享同一套 3D 模型常量
（features.FACE_3D_MODEL / POSE_LANDMARK_IDX），保证头姿可解、公式可核对。

坐标约定：模型坐标 x 右、y 下、z 远离相机；脸朝 -z（与 features.FACE_3D_MODEL 一致）。
投影：x_img = f * X / Z + cx, y_img = f * Y / Z + cy，f ≈ 图像宽度（契约 §7）。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from app.features import (
    EAR_LEFT_IDX,
    EAR_RIGHT_IDX,
    FACE_3D_MODEL,
    FACE_LEFT_IDX,
    FACE_RIGHT_IDX,
    MAR_BOTTOM_IDX,
    MAR_LEFT_IDX,
    MAR_RIGHT_IDX,
    MAR_TOP_IDX,
    POSE_LANDMARK_IDX,
    compute_face_bbox,
)

# 合成相机参数（mm / px）
CAMERA_DISTANCE_MM = 600.0
FOCAL_SCALE = 1.0  # focal = image_width * FOCAL_SCALE

# 人脸几何常量（mm）
EYE_WIDTH_MM = 30.0  # 33-133 / 362-263 眼裂宽
EYE_Y_MM = -18.0
EYE_POS_X_MM = 40.0  # 眼中心到鼻梁的横向距离
FACE_WIDTH_MM = 160.0  # 234-454
MOUTH_CORNER_Y_MM = 48.0
MOUTH_CORNER_X_MM = 32.0
MOUTH_INNER_Y_MM = 42.0
MOUTH_OPEN_Z_MM = 8.0

# 场景在 20s@15fps 内的帧段（含首尾）
FRAMES = 300
FPS = 15
BLINK_SEGMENTS = ((38, 50), (113, 125), (188, 200), (263, 275))  # 每 5s 一次，时间戳跨度 800ms
YAWN_SEGMENTS = ((75, 104), (150, 179), (225, 254))  # 5s/10s/15s 起，跨度 2000ms
NORMAL_BLINK_SEGMENT = (149, 151)  # 3 次/分轻眨眼，时间戳跨度约 133ms
HEAD_DOWN_SEGMENT = (90, 209)  # 6s~14s，跨度 8000ms
HEAD_DOWN_PITCH_DEG = 30.0
YAWN_PITCH_DEG = 10.0
#: 3D 嘴部张开目标。10° 低头 + 透视投影会让图像域 MAR 略小于 3D 目标，
#: 取 0.82 使投影后图像域 MAR≈0.75（与契约 §12 的「MAR 0.75」对齐；实测见 docs/03-features.md）。
YAWN_MAR_3D = 0.82


def rotation_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """R = Rz(roll) @ Ry(yaw) @ Rx(pitch)；pitch>0 = 低头（视线向下）。"""
    p, y, r = (math.radians(float(v)) for v in (pitch_deg, yaw_deg, roll_deg))
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    cr, sr = math.cos(r), math.sin(r)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _filler_indices() -> list[int]:
    explicit = set(POSE_LANDMARK_IDX) | set(EAR_LEFT_IDX) | set(EAR_RIGHT_IDX) | {
        MAR_TOP_IDX,
        MAR_BOTTOM_IDX,
        MAR_LEFT_IDX,
        MAR_RIGHT_IDX,
        FACE_LEFT_IDX,
        FACE_RIGHT_IDX,
    }
    fillers = [i for i in range(468) if i not in explicit]
    return fillers


_FILLERS = _filler_indices()

#: 填充点的静态基准坐标（其他业务点每帧按 EAR/MAR 调整，填充点固定）。
_FILLER_BASE = np.zeros((len(_FILLERS), 3), dtype=np.float64)
for _k, _idx in enumerate(_FILLERS):
    _u = (_k + 0.5) / len(_FILLERS)
    _theta = 2.0 * math.pi * ((_k * 0.6180339887498949) % 1.0)
    _radius = 82.0 * math.sqrt(_u)
    _FILLER_BASE[_k] = (_radius * math.cos(_theta), -5.0 + _radius * math.sin(_theta) * 1.05, -8.0 + 18.0 * _u)


def build_face_state(ear: float, mar: float) -> np.ndarray:
    """给定目标 EAR / MAR，构造 468×3 关键点（mm）。"""
    pts = np.zeros((468, 3), dtype=np.float64)
    pts[_FILLERS] = _FILLER_BASE

    for idx, coord in zip(POSE_LANDMARK_IDX, FACE_3D_MODEL):
        pts[idx] = coord

    # 眼裂：p1/p4 为内外眼角（宽 30mm），p2/p3 上眼睑、p5/p6 下眼睑。
    # 上下眼睑点与各自配对点 x 相同（p2-p6、p3-p5 垂直），使 EAR 恰为 h/EYE_WIDTH。
    half_h = float(ear) * EYE_WIDTH_MM / 2.0
    right_cx = -EYE_POS_X_MM
    left_cx = EYE_POS_X_MM
    right_outer, right_inner = right_cx - EYE_WIDTH_MM / 2, right_cx + EYE_WIDTH_MM / 2
    left_inner, left_outer = left_cx - EYE_WIDTH_MM / 2, left_cx + EYE_WIDTH_MM / 2
    # 右眼组 33 组：p1=33 外角，p4=133 内角；p2=160,p3=158 上，p5=153,p6=144 下
    pts[EAR_RIGHT_IDX[0]] = (right_outer, EYE_Y_MM, 0.0)
    pts[EAR_RIGHT_IDX[1]] = (right_outer + 10.0, EYE_Y_MM - half_h, 0.0)
    pts[EAR_RIGHT_IDX[2]] = (right_inner - 10.0, EYE_Y_MM - half_h, 0.0)
    pts[EAR_RIGHT_IDX[3]] = (right_inner, EYE_Y_MM, 0.0)
    pts[EAR_RIGHT_IDX[4]] = (right_inner - 10.0, EYE_Y_MM + half_h, 0.0)
    pts[EAR_RIGHT_IDX[5]] = (right_outer + 10.0, EYE_Y_MM + half_h, 0.0)
    # 左眼组 362 组：p1=362 外角，p4=263 内角
    pts[EAR_LEFT_IDX[0]] = (left_outer, EYE_Y_MM, 0.0)
    pts[EAR_LEFT_IDX[1]] = (left_inner + 10.0, EYE_Y_MM - half_h, 0.0)
    pts[EAR_LEFT_IDX[2]] = (left_outer - 10.0, EYE_Y_MM - half_h, 0.0)
    pts[EAR_LEFT_IDX[3]] = (left_inner, EYE_Y_MM, 0.0)
    pts[EAR_LEFT_IDX[4]] = (left_outer - 10.0, EYE_Y_MM + half_h, 0.0)
    pts[EAR_LEFT_IDX[5]] = (left_inner + 10.0, EYE_Y_MM + half_h, 0.0)

    # 嘴：13 上唇内缘固定，14 下唇内缘由 MAR 反推；61/291 嘴角固定。
    mouth_gap = float(mar) * 2.0 * FACE_WIDTH_MM - 2.0 * MOUTH_CORNER_X_MM
    pts[MAR_TOP_IDX] = (0.0, MOUTH_INNER_Y_MM, MOUTH_OPEN_Z_MM)
    pts[MAR_BOTTOM_IDX] = (0.0, MOUTH_INNER_Y_MM + max(0.0, mouth_gap), MOUTH_OPEN_Z_MM)
    pts[MAR_LEFT_IDX] = (-MOUTH_CORNER_X_MM, MOUTH_CORNER_Y_MM, MOUTH_OPEN_Z_MM)
    pts[MAR_RIGHT_IDX] = (MOUTH_CORNER_X_MM, MOUTH_CORNER_Y_MM, MOUTH_OPEN_Z_MM)
    pts[FACE_LEFT_IDX] = (-FACE_WIDTH_MM / 2.0, 10.0, -5.0)
    pts[FACE_RIGHT_IDX] = (FACE_WIDTH_MM / 2.0, 10.0, -5.0)
    return pts


def project(points: np.ndarray, rotation: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    camera_points = points @ rotation.T + np.array([0.0, 0.0, CAMERA_DISTANCE_MM])
    focal = image_width * FOCAL_SCALE
    z = camera_points[:, 2]
    x = focal * camera_points[:, 0] / z + image_width / 2.0
    y = focal * camera_points[:, 1] / z + image_height / 2.0
    return np.stack([x, y], axis=1)


def _segment_state(scenario: str, index: int, rng: np.random.Generator) -> tuple[float, float, float, float, float]:
    """返回 (ear, mar, pitch, yaw, roll)。"""
    ear, mar = 0.30, 0.20
    pitch, yaw, roll = 0.0, 0.0, 0.0
    if scenario == "normal":
        if NORMAL_BLINK_SEGMENT[0] <= index <= NORMAL_BLINK_SEGMENT[1]:
            ear = 0.10
    elif scenario == "blink":
        for start, end in BLINK_SEGMENTS:
            if start <= index <= end:
                ear = 0.08
                break
    elif scenario == "yawn":
        pitch = YAWN_PITCH_DEG
        for start, end in YAWN_SEGMENTS:
            if start <= index <= end:
                mar = YAWN_MAR_3D
                break
    elif scenario == "head_down":
        if HEAD_DOWN_SEGMENT[0] <= index <= HEAD_DOWN_SEGMENT[1]:
            pitch = HEAD_DOWN_PITCH_DEG
    else:
        raise ValueError(f"未知场景：{scenario}")

    # 场景内自然抖动：轻眨眼/呼吸级 EAR 波动 + 头部小晃动
    ear += float(rng.normal(0.0, 0.006))
    mar += float(rng.normal(0.0, 0.006))
    pitch += float(rng.normal(0.0, 1.0))
    yaw += float(rng.normal(0.0, 1.2))
    roll += float(rng.normal(0.0, 1.2))
    return max(0.0, ear), max(0.0, mar), pitch, yaw, roll


def generate_scenario(
    scenario: str,
    frames: int = FRAMES,
    fps: int = FPS,
    image_size: tuple[int, int] = (640, 480),
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """生成单个场景的 landmarks / timestamps_ms / face_bbox。"""
    if scenario not in ("normal", "blink", "yawn", "head_down"):
        raise ValueError(f"未知场景：{scenario}")
    if seed is None:
        seed = {"normal": 11, "blink": 22, "yawn": 33, "head_down": 44}[scenario]
    rng = np.random.default_rng(seed)
    width, height = image_size
    landmarks = np.zeros((frames, 468, 3), dtype=np.float32)
    timestamps_ms = np.zeros((frames,), dtype=np.int64)
    face_bbox = np.zeros((frames, 4), dtype=np.float32)
    for i in range(frames):
        ear, mar, pitch, yaw, roll = _segment_state(scenario, i, rng)
        points = build_face_state(ear, mar)
        points = points + rng.normal(0.0, 0.35, points.shape)  # 关键点级噪声（亚毫米）
        rotation = rotation_matrix(pitch, yaw, roll)
        projection = project(points, rotation, width, height)
        landmarks[i] = np.concatenate([projection, np.zeros((468, 1), dtype=np.float64)], axis=1).astype(np.float32)
        timestamps_ms[i] = int(round(i * 1000.0 / fps))
        face_bbox[i] = np.asarray(compute_face_bbox(landmarks[i], width, height), dtype=np.float32)
    return {"landmarks": landmarks, "timestamps_ms": timestamps_ms, "face_bbox": face_bbox}


def save_fixture(scenario: str, out_dir: Path | str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = generate_scenario(scenario)
    path = out / f"{scenario}.npz"
    np.savez_compressed(path, **data)
    return path


def write_manifest(out_dir: Path | str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for scenario in ("normal", "blink", "yawn", "head_down"):
        path = out / f"{scenario}.npz"
        if not path.exists():
            save_fixture(scenario, out)
        with np.load(path) as npz:
            manifest.append(
                {
                    "scenario": scenario,
                    "frames": int(npz["landmarks"].shape[0]),
                    "fps": FPS,
                    "duration_s": round(float(npz["timestamps_ms"][-1] - npz["timestamps_ms"][0]) / 1000.0, 3),
                    "file": path.name,
                    "bytes": path.stat().st_size,
                }
            )
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


if __name__ == "__main__":  # pragma: no cover
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/fixtures")
    for name in ("normal", "blink", "yawn", "head_down"):
        print("wrote", save_fixture(name, target))
    print("wrote", write_manifest(target))
