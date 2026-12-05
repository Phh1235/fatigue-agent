"""疲劳特征计算：EAR / MAR / PERCLOS / 连续闭眼时长 / 头部姿态 / 平滑 / 丢帧门控。

公式与索引严格照契约 §7：
- 左眼 = 362 组 `(362, 385, 387, 263, 373, 380)`，右眼 = 33 组 `(33, 160, 158, 133, 153, 144)`；
- EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)，双眼取平均；
- MAR = (|p13-p14| + |p61-p291|) / (2 * |234-454|)；
- 所有窗口按时间戳（毫秒）计算，不假设固定帧率；
- 头部姿态 solvePnP 6 点 + Rodrigues + RQDecomp3x3，焦距≈图宽；
- One Euro(min_cutoff=1.0, beta=0.05, d_cutoff=1.0) 平滑；
- 相邻帧人脸框 IoU < 0.3 丢帧并重置连续闭眼计数。

注意：本模块只做几何量，不做风险判级（判级在 app/risk/rules_engine.py 读 YAML）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

try:  # OpenCV 用于 solvePnP；缺失时 headPose 降级为 None，其余特征仍可算。
    import cv2  # type: ignore
except Exception:  # pragma: no cover - 环境相关
    cv2 = None  # type: ignore

# ---------------------------------------------------------------------------
# 索引常量（与契约 §7 逐字一致；也是 docs/03-features.md 的出处）
# ---------------------------------------------------------------------------
EAR_LEFT_IDX: tuple[int, ...] = (362, 385, 387, 263, 373, 380)
EAR_RIGHT_IDX: tuple[int, ...] = (33, 160, 158, 133, 153, 144)

MAR_TOP_IDX = 13
MAR_BOTTOM_IDX = 14
MAR_LEFT_IDX = 61
MAR_RIGHT_IDX = 291

FACE_LEFT_IDX = 234
FACE_RIGHT_IDX = 454

#: 6 个 3D 模型点对应的人脸关键点：鼻尖 / 下巴 / 左右眼外角 / 左右嘴角。
#: 注意眼外角用 33（像左）与 362（像右）——两者才是左右眼外角；263/133 是内角。
POSE_LANDMARK_IDX: tuple[int, ...] = (1, 152, 33, 362, 61, 291)

#: 3D 模型点，单位 mm；坐标约定 = 相机坐标系：x 向右、y 向下、z 远离相机（脸朝 -z）。
#: 来源：MediaPipe canonical face model 的量级近似（自行定义，非上游代码常量）。
FACE_3D_MODEL = np.array(
    [
        [0.0, 0.0, -25.0],  # 1 鼻尖（向相机凸出）
        [0.0, 62.0, 5.0],  # 152 下巴
        [-55.0, -18.0, 0.0],  # 33 右眼外角（图像左）
        [55.0, -18.0, 0.0],  # 362 左眼外角（图像右）
        [-32.0, 48.0, 8.0],  # 61 右嘴角
        [32.0, 48.0, 8.0],  # 291 左嘴角
    ],
    dtype=np.float64,
)

DEFAULT_IMAGE_SIZE = (640, 480)
DEFAULT_EAR_THRESHOLD = 0.18
CALIBRATION_FRAMES = 300
CALIBRATION_SCALE = 0.55
CALIBRATION_MIN = 0.12
CALIBRATION_MAX = 0.22
YAWN_MAR_THRESHOLD = 0.6
YAWN_MIN_MS = 1500
PERCLOS_SHORT_MS = 30_000
PERCLOS_LONG_MS = 60_000
YAWN_WINDOW_MS = 60_000
IOU_GATE = 0.3
DISTRACTION_PITCH_DEG = 25.0

# One Euro 默认参数（契约 §7）
ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.05
ONE_EURO_D_CUTOFF = 1.0


# ---------------------------------------------------------------------------
# 基础几何
# ---------------------------------------------------------------------------
def _xy(landmarks: np.ndarray, idx: int) -> np.ndarray:
    return np.asarray(landmarks[idx, :2], dtype=np.float64)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def eye_aspect_ratio(points: Sequence[Sequence[float]] | np.ndarray) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)，points 顺序为 p1..p6（2D/3D 均可）。"""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (6, 2) and pts.shape != (6, 3):
        raise ValueError(f"EAR 需要 6 个点，收到 shape={pts.shape}")
    p1, p2, p3, p4, p5, p6 = pts
    numer = _dist(p2, p6) + _dist(p3, p5)
    denom = 2.0 * _dist(p1, p4)
    if denom <= 1e-9:
        return 0.0
    return float(numer / denom)


def compute_ear(landmarks: np.ndarray) -> dict[str, float]:
    """返回左/右眼 EAR 与双眼均值。左眼=362 组，右眼=33 组。"""
    left = eye_aspect_ratio(np.asarray(landmarks)[list(EAR_LEFT_IDX), :2])
    right = eye_aspect_ratio(np.asarray(landmarks)[list(EAR_RIGHT_IDX), :2])
    return {"earLeft": left, "earRight": right, "ear": (left + right) / 2.0}


def compute_mar(landmarks: np.ndarray) -> float:
    """MAR = (|p13-p14| + |p61-p291|) / (2 * |p234-p454|)。"""
    lm = np.asarray(landmarks)
    vertical = _dist(_xy(lm, MAR_TOP_IDX), _xy(lm, MAR_BOTTOM_IDX))
    horizontal = _dist(_xy(lm, MAR_LEFT_IDX), _xy(lm, MAR_RIGHT_IDX))
    face_width = _dist(_xy(lm, FACE_LEFT_IDX), _xy(lm, FACE_RIGHT_IDX))
    if face_width <= 1e-9:
        return 0.0
    return float((vertical + horizontal) / (2.0 * face_width))


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """两个 [x1,y1,x2,y2] 框的 IoU。"""
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 1e-9:
        return 1.0 if (area_a == 0 and area_b == 0) else 0.0
    return float(inter / union)


def compute_face_bbox(
    landmarks: np.ndarray,
    image_width: int = DEFAULT_IMAGE_SIZE[0],
    image_height: int = DEFAULT_IMAGE_SIZE[1],
    padding_ratio: float = 0.08,
) -> list[float]:
    """从关键点估计人脸框（像素坐标），供 IoU 丢帧门控使用。"""
    lm = np.asarray(landmarks, dtype=np.float64)
    xs = lm[:, 0]
    ys = lm[:, 1]
    x1, x2 = float(np.nanmin(xs)), float(np.nanmax(xs))
    y1, y2 = float(np.nanmin(ys)), float(np.nanmax(ys))
    pad_x = max(4.0, (x2 - x1) * padding_ratio)
    pad_y = max(4.0, (y2 - y1) * padding_ratio)
    return [
        max(0.0, x1 - pad_x),
        max(0.0, y1 - pad_y),
        min(float(image_width), x2 + pad_x),
        min(float(image_height), y2 + pad_y),
    ]


def gaze_offset(landmarks: np.ndarray) -> float:
    """视线水平偏移代理：鼻尖 x 相对双眼中点 x 的偏移 / 脸宽，裁剪到 [-1,1]。

    没有虹膜跟踪时，用鼻尖-眼线中点的几何偏移作为粗略横向视线偏移；
    头部 pitch 向下（>25°）单独作为「视线向下」的代理（见 FeatureExtractor.distraction）。
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    eye_mid = (_xy(lm, 33) + _xy(lm, 362)) / 2.0
    nose = _xy(lm, 1)
    face_width = _dist(_xy(lm, FACE_LEFT_IDX), _xy(lm, FACE_RIGHT_IDX))
    if face_width <= 1e-9:
        return 0.0
    return float(np.clip((nose[0] - eye_mid[0]) / face_width, -1.0, 1.0))


def head_pose(
    landmarks: np.ndarray,
    image_width: int = DEFAULT_IMAGE_SIZE[0],
    image_height: int = DEFAULT_IMAGE_SIZE[1],
    focal_scale: float = 1.0,
) -> dict[str, float] | None:
    """solvePnP 6 点估计头部姿态角（度），焦距≈图宽。

    返回 {"pitch","yaw","roll","reprojectionError"}；OpenCV 缺失或点异常时返回 None。
    pitch>0 表示低头（视线向下）；yaw>0 表示向右转头；roll 为图像平面内滚转。
    """
    if cv2 is None:  # pragma: no cover - 环境相关
        return None
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.shape[0] < 468:
        return None
    image_points = lm[list(POSE_LANDMARK_IDX), :2].astype(np.float64)
    if not np.isfinite(image_points).all():
        return None
    focal = float(image_width) * focal_scale
    camera_matrix = np.array(
        [[focal, 0.0, image_width / 2.0], [0.0, focal, image_height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    # 近正面 + 微小噪声时 ITERATIVE 会跳到镜像解（roll 翻转 180°）；SQPNP 对
    # 近平面/近似共面的 6 点更稳（OpenCV>=4.5）。旧版本回退 ITERATIVE。
    flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE) if cv2 is not None else None
    ok, rvec, tvec = cv2.solvePnP(
        FACE_3D_MODEL,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=flag,
    )
    if not ok and flag != cv2.SOLVEPNP_ITERATIVE:
        ok, rvec, tvec = cv2.solvePnP(
            FACE_3D_MODEL,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    if not ok or rvec is None:
        return None
    rotation_matrix, _ = cv2.Rodrigues(rvec)
    euler = cv2.RQDecomp3x3(rotation_matrix)[0]
    projection, _ = cv2.projectPoints(FACE_3D_MODEL, rvec, tvec, camera_matrix, dist_coeffs)
    reproj = float(np.mean(np.linalg.norm(projection.reshape(-1, 2) - image_points, axis=1)))
    return {
        "pitch": float(euler[0]),
        "yaw": float(euler[1]),
        "roll": float(euler[2]),
        "reprojectionError": reproj,
    }


# ---------------------------------------------------------------------------
# One Euro 平滑
# ---------------------------------------------------------------------------
class _LowPassFilter:
    def __init__(self, cutoff: float) -> None:
        self.cutoff = float(cutoff)
        self._y: float | None = None
        self._alpha = 1.0

    def filter(self, value: float, dt: float) -> float:
        if dt <= 0 or self.cutoff <= 0:
            return value if self._y is None else self._y
        tau = 1.0 / (2.0 * math.pi * self.cutoff)
        alpha = 1.0 / (1.0 + tau / dt)
        self._alpha = alpha
        if self._y is None:
            self._y = value
        else:
            self._y = alpha * value + (1.0 - alpha) * self._y
        return self._y


class OneEuroFilter:
    """1€ 滤波器（Casiez et al. 2012）：min_cutoff=1.0, beta=0.05, d_cutoff=1.0。"""

    def __init__(
        self,
        min_cutoff: float = ONE_EURO_MIN_CUTOFF,
        beta: float = ONE_EURO_BETA,
        d_cutoff: float = ONE_EURO_D_CUTOFF,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_filter = _LowPassFilter(min_cutoff)
        self._dx_filter = _LowPassFilter(d_cutoff)
        self._last_value: float | None = None
        self._last_time: float | None = None

    def reset(self) -> None:
        self._x_filter = _LowPassFilter(self.min_cutoff)
        self._dx_filter = _LowPassFilter(self.d_cutoff)
        self._last_value = None
        self._last_time = None

    def filter(self, value: float, timestamp_s: float) -> float:
        value = float(value)
        if self._last_time is None or self._last_value is None or timestamp_s <= self._last_time:
            self._last_time = timestamp_s
            self._last_value = value
            return self._x_filter.filter(value, 1.0 / 30.0)
        dt = timestamp_s - self._last_time
        dx = (value - self._last_value) / dt
        edx = self._dx_filter.filter(dx, dt)
        cutoff = self.min_cutoff + self.beta * abs(edx)
        self._x_filter.cutoff = cutoff
        filtered = self._x_filter.filter(value, dt)
        self._last_time = timestamp_s
        self._last_value = value
        return filtered


# ---------------------------------------------------------------------------
# 逐帧特征
# ---------------------------------------------------------------------------
def _to_pixels(landmarks: np.ndarray, image_width: int, image_height: int) -> np.ndarray:
    """归一化坐标（0~1）→ 像素坐标；已是像素坐标则原样返回。"""
    lm = np.asarray(landmarks, dtype=np.float64)
    finite = lm[:, :2][np.isfinite(lm[:, :2])]
    if finite.size == 0:
        return lm
    if float(np.nanmax(np.abs(finite))) <= 2.0:
        out = lm.copy()
        out[:, 0] *= image_width
        out[:, 1] *= image_height
        return out
    return lm


@dataclass
class FeatureFrame:
    timestampMs: int
    ear: float
    earLeft: float
    earRight: float
    mar: float
    perclos30s: float
    perclos60s: float
    closedDurationMs: int
    yawnCount60s: int
    earThreshold: float
    headPose: dict[str, float] | None
    gazeOffset: float
    distraction: bool
    dropped: bool = False
    faceIou: float = 1.0

    def to_features_payload(self) -> dict[str, Any]:
        """转成 POST /events 的 features 结构。"""
        payload: dict[str, Any] = {
            "ear": round(self.ear, 4),
            "earLeft": round(self.earLeft, 4),
            "earRight": round(self.earRight, 4),
            "mar": round(self.mar, 4),
            "perclos30s": round(self.perclos30s, 4),
            "perclos60s": round(self.perclos60s, 4),
            "closedDurationMs": int(self.closedDurationMs),
            "yawnCount60s": int(self.yawnCount60s),
        }
        if self.headPose is not None:
            payload["headPose"] = {
                "pitch": round(self.headPose["pitch"], 2),
                "yaw": round(self.headPose["yaw"], 2),
                "roll": round(self.headPose["roll"], 2),
            }
        if self.gazeOffset is not None:
            payload["gazeOffset"] = round(self.gazeOffset, 4)
        return payload

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestampMs": self.timestampMs,
            "ear": round(self.ear, 4),
            "earLeft": round(self.earLeft, 4),
            "earRight": round(self.earRight, 4),
            "mar": round(self.mar, 4),
            "perclos30s": round(self.perclos30s, 4),
            "perclos60s": round(self.perclos60s, 4),
            "closedDurationMs": int(self.closedDurationMs),
            "yawnCount60s": int(self.yawnCount60s),
            "earThreshold": round(self.earThreshold, 4),
            "headPose": (
                {k: round(v, 2) for k, v in self.headPose.items() if k != "reprojectionError"}
                if self.headPose
                else None
            ),
            "gazeOffset": round(self.gazeOffset, 4),
            "distraction": self.distraction,
            "dropped": self.dropped,
            "faceIou": round(self.faceIou, 4),
        }


class FeatureExtractor:
    """逐帧关键点 → FeatureFrame（有状态：窗口/连续闭眼/哈欠/平滑/门控）。"""

    def __init__(
        self,
        ear_threshold: float = DEFAULT_EAR_THRESHOLD,
        calibrate: bool = False,
        image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
        iou_gate: float = IOU_GATE,
        smoothing: bool = True,
        yawn_mar_threshold: float = YAWN_MAR_THRESHOLD,
        yawn_min_ms: int = YAWN_MIN_MS,
        perclos_short_ms: int = PERCLOS_SHORT_MS,
        perclos_long_ms: int = PERCLOS_LONG_MS,
        distraction_pitch_deg: float = DISTRACTION_PITCH_DEG,
    ) -> None:
        self.image_width, self.image_height = int(image_size[0]), int(image_size[1])
        self.ear_threshold = float(ear_threshold)
        self.calibrate = bool(calibrate)
        self.iou_gate = float(iou_gate)
        self.smoothing = bool(smoothing)
        self.yawn_mar_threshold = float(yawn_mar_threshold)
        self.yawn_min_ms = int(yawn_min_ms)
        self.perclos_short_ms = int(perclos_short_ms)
        self.perclos_long_ms = int(perclos_long_ms)
        self.distraction_pitch_deg = float(distraction_pitch_deg)
        self.reset()

    # -- 状态重置 -------------------------------------------------------
    def reset(self) -> None:
        self._prev_bbox: list[float] | None = None
        self._last_ts: int | None = None
        self._first_ts: int | None = None
        self._closed_start_ms: int | None = None
        self._window: list[tuple[int, bool]] = []
        self._mar_high_start_ms: int | None = None
        self._yawn_times: list[int] = []
        self._calib_ears: list[float] = []
        self._threshold_finalized = False
        self._filters: dict[str, OneEuroFilter] = {
            key: OneEuroFilter() for key in ("ear", "earLeft", "earRight", "mar", "pitch", "yaw", "roll")
        }
        self._last_feature: FeatureFrame | None = None

    # -- 内部 -----------------------------------------------------------
    def _smooth(self, key: str, value: float, t_seconds: float) -> float:
        if not self.smoothing:
            return float(value)
        return self._filters[key].filter(value, t_seconds)

    def _calibrate_threshold(self, ear_value: float) -> None:
        if not self.calibrate or self._threshold_finalized:
            return
        if len(self._calib_ears) < CALIBRATION_FRAMES:
            self._calib_ears.append(ear_value)
        if len(self._calib_ears) >= CALIBRATION_FRAMES:
            median = float(np.median(self._calib_ears))
            threshold = median * CALIBRATION_SCALE
            self.ear_threshold = float(min(CALIBRATION_MAX, max(CALIBRATION_MIN, threshold)))
            self._threshold_finalized = True

    def _update_window(self, ts: int, closed: bool) -> None:
        self._window.append((ts, closed))
        cutoff = ts - self.perclos_long_ms
        while self._window and self._window[0][0] < cutoff:
            self._window.pop(0)

    def _perclos(self, ts: int, window_ms: int) -> float:
        start = ts - window_ms
        samples = [(t, c) for (t, c) in self._window if t >= start]
        if not samples:
            return 0.0
        return sum(1 for _, c in samples if c) / len(samples)

    def _update_yawn(self, ts: int, mar_value: float) -> int:
        if mar_value > self.yawn_mar_threshold:
            if self._mar_high_start_ms is None:
                self._mar_high_start_ms = ts
        else:
            if self._mar_high_start_ms is not None:
                if ts - self._mar_high_start_ms >= self.yawn_min_ms:
                    self._yawn_times.append(ts)
                self._mar_high_start_ms = None
        cutoff = ts - YAWN_WINDOW_MS
        self._yawn_times = [t for t in self._yawn_times if t >= cutoff]
        return len(self._yawn_times)

    # -- 主流程 ---------------------------------------------------------
    def process_frame(
        self,
        landmarks: np.ndarray,
        timestamp_ms: int,
        face_bbox: Sequence[float] | None = None,
    ) -> FeatureFrame:
        """处理一帧 468×3 关键点，返回特征（不修改全局 DB）。"""
        lm = np.asarray(landmarks, dtype=np.float64)
        if lm.ndim != 2 or lm.shape[1] < 2:
            raise ValueError(f"landmarks 形状非法：{lm.shape}")
        if lm.shape[0] < 468:
            raise ValueError(f"landmarks 至少需要 468 个点，收到 {lm.shape[0]}")
        ts = int(timestamp_ms)
        if self._last_ts is not None and ts <= self._last_ts:
            raise ValueError(f"timestamp 必须严格递增：{ts} <= {self._last_ts}")
        if self._first_ts is None:
            self._first_ts = ts
        t_seconds = (ts - self._first_ts) / 1000.0

        lm = _to_pixels(lm, self.image_width, self.image_height)
        bbox = [float(v) for v in face_bbox] if face_bbox is not None else compute_face_bbox(
            lm, self.image_width, self.image_height
        )
        face_iou = 1.0
        dropped = False
        if self._prev_bbox is not None:
            face_iou = bbox_iou(self._prev_bbox, bbox)
            dropped = face_iou < self.iou_gate
        self._prev_bbox = bbox

        raw_ear = compute_ear(lm)
        raw_mar = compute_mar(lm)
        pose = head_pose(lm, self.image_width, self.image_height)

        if dropped:
            # 丢帧：不更新任何时间窗，重置连续闭眼/哈欠连续性（防换人/遮脸导致假疲劳）
            self._closed_start_ms = None
            self._mar_high_start_ms = None
            last = self._last_feature
            frame = FeatureFrame(
                timestampMs=ts,
                ear=last.ear if last else raw_ear["ear"],
                earLeft=last.earLeft if last else raw_ear["earLeft"],
                earRight=last.earRight if last else raw_ear["earRight"],
                mar=last.mar if last else raw_mar,
                perclos30s=last.perclos30s if last else 0.0,
                perclos60s=last.perclos60s if last else 0.0,
                closedDurationMs=0,
                yawnCount60s=len(self._yawn_times),
                earThreshold=self.ear_threshold,
                headPose=last.headPose if last else None,
                gazeOffset=last.gazeOffset if last else 0.0,
                distraction=False,
                dropped=True,
                faceIou=face_iou,
            )
            self._last_ts = ts
            self._last_feature = frame
            return frame

        # 平滑值仅用于展示/趋势与头姿去抖；闭眼/哈欠/PERCLOS 的阈值判定用原始值，
        # 避免 1€ 滤波的相位滞后把 800ms 眨眼量成更短（docs/03-features.md 写明该取舍）。
        ear = self._smooth("ear", raw_ear["ear"], t_seconds)
        ear_left = self._smooth("earLeft", raw_ear["earLeft"], t_seconds)
        ear_right = self._smooth("earRight", raw_ear["earRight"], t_seconds)
        mar = self._smooth("mar", raw_mar, t_seconds)

        self._calibrate_threshold(raw_ear["ear"])

        closed = raw_ear["ear"] < self.ear_threshold
        if closed:
            if self._closed_start_ms is None:
                self._closed_start_ms = ts
            closed_duration = ts - self._closed_start_ms
        else:
            self._closed_start_ms = None
            closed_duration = 0

        self._update_window(ts, closed)
        perclos_short = self._perclos(ts, self.perclos_short_ms)
        perclos_long = self._perclos(ts, self.perclos_long_ms)
        yawn_count = self._update_yawn(ts, raw_mar)

        smoothed_pose: dict[str, float] | None = None
        distraction = False
        if pose is not None:
            smoothed_pose = {
                "pitch": self._smooth("pitch", pose["pitch"], t_seconds),
                "yaw": self._smooth("yaw", pose["yaw"], t_seconds),
                "roll": self._smooth("roll", pose["roll"], t_seconds),
                "reprojectionError": pose["reprojectionError"],
            }
            # 没有虹膜跟踪：pitch 向下 >25° 作为「视线向下」的代理（契约 §7）
            distraction = smoothed_pose["pitch"] > self.distraction_pitch_deg

        frame = FeatureFrame(
            timestampMs=ts,
            ear=ear,
            earLeft=ear_left,
            earRight=ear_right,
            mar=mar,
            perclos30s=perclos_short,
            perclos60s=perclos_long,
            closedDurationMs=int(closed_duration),
            yawnCount60s=yawn_count,
            earThreshold=self.ear_threshold,
            headPose=smoothed_pose,
            gazeOffset=gaze_offset(lm),
            distraction=distraction,
            dropped=False,
            faceIou=face_iou,
        )
        self._last_ts = ts
        self._last_feature = frame
        return frame

    def process_sequence(
        self,
        frames: Iterable[tuple[np.ndarray, int, Sequence[float] | None]],
    ) -> list[FeatureFrame]:
        return [self.process_frame(lm, ts, bbox) for lm, ts, bbox in frames]

    def finalize(self) -> None:
        """视频结束时若哈欠持续中且已超阈值，补计一次。"""
        if self._last_ts is None or self._mar_high_start_ms is None:
            return
        if self._last_ts - self._mar_high_start_ms >= self.yawn_min_ms:
            if not self._yawn_times or self._yawn_times[-1] != self._last_ts:
                self._yawn_times.append(self._last_ts)
        self._mar_high_start_ms = None
