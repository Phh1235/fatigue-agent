"""特征公式/窗口/滤波/门控/头姿单测：断言值来自手算。"""

from __future__ import annotations

import numpy as np
import pytest

from app.features import (
    EAR_LEFT_IDX,
    EAR_RIGHT_IDX,
    FACE_3D_MODEL,
    POSE_LANDMARK_IDX,
    FeatureExtractor,
    bbox_iou,
    compute_ear,
    compute_mar,
    eye_aspect_ratio,
    head_pose,
    OneEuroFilter,
)
from app.vision.synthetic import build_face_state, project, rotation_matrix


def _landmarks184() -> np.ndarray:
    """假关键点：x/y 为像素坐标（>2 不会被当作归一化坐标缩放）。"""
    lm = np.full((468, 3), 500.0, dtype=np.float64)
    lm[:, 2] = 0.0
    left = [(400, 200), (410, 210), (420, 215), (430, 200), (420, 205), (410, 205)]
    right = [(600, 200), (610, 210), (620, 215), (630, 200), (620, 205), (610, 205)]
    for idx, (x, y) in zip(EAR_LEFT_IDX, left):
        lm[idx, :2] = (x, y)
    for idx, (x, y) in zip(EAR_RIGHT_IDX, right):
        lm[idx, :2] = (x, y)
    # MAR：上唇 13 / 下唇 14（间距 30），嘴角 61/291（间距 100），脸宽 234/454（间距 200）
    lm[13, :2] = (500, 200)
    lm[14, :2] = (500, 230)
    lm[61, :2] = (450, 215)
    lm[291, :2] = (550, 215)
    lm[234, :2] = (400, 180)
    lm[454, :2] = (600, 180)
    return lm


def test_eye_aspect_ratio_hand_computed():
    points = [(400, 200), (410, 210), (420, 215), (430, 200), (420, 205), (410, 205)]
    # (|p2-p6| + |p3-p5|) / (2*|p1-p4|) = (5 + 10) / (2*30)
    assert eye_aspect_ratio(points) == pytest.approx(15 / 60)


def test_compute_ear_uses_contract_indices_both_eyes():
    result = compute_ear(_landmarks184())
    assert result["earLeft"] == pytest.approx(0.25)
    assert result["earRight"] == pytest.approx(0.25)
    assert result["ear"] == pytest.approx(0.25)
    assert EAR_LEFT_IDX == (362, 385, 387, 263, 373, 380)
    assert EAR_RIGHT_IDX == (33, 160, 158, 133, 153, 144)


def test_compute_mar_hand_computed():
    # (|13-14| + |61-291|) / (2*|234-454|) = (30 + 100) / (2*200)
    assert compute_mar(_landmarks184()) == pytest.approx(130 / 400)


def _synthetic_frames(ears: list[float], timestamps: list[int], mar: float = 0.2):
    rotation = np.eye(3)
    return [
        (project(build_face_state(ear, mar), rotation, 640, 480), ts, None)
        for ear, ts in zip(ears, timestamps)
    ]


def test_perclos_uses_timestamps_not_frame_rate():
    # 稀疏非等距采样：只有按时间戳切窗才得到 30s=1/2、60s=4/5；
    # 若错误地按帧数（例如 30fps）切窗，结果会完全不同。
    ears = [0.08, 0.08, 0.08, 0.08, 0.30]
    timestamps = [0, 500, 1500, 31000, 32000]
    extractor = FeatureExtractor(calibrate=False, smoothing=False)
    frames = [extractor.process_frame(lm, ts) for lm, ts, _ in _synthetic_frames(ears, timestamps)]
    # 30s 窗口只覆盖 ts=31000 与 32000 两帧，其中 1 帧闭眼
    assert frames[-1].perclos30s == pytest.approx(1 / 2)
    # 60s 窗口覆盖全部 5 帧，其中 4 帧闭眼
    assert frames[-1].perclos60s == pytest.approx(4 / 5)
    # 中间帧（ts=2000）窗口内 3 帧全部闭眼
    assert frames[2].perclos30s == pytest.approx(1.0)


def test_closed_duration_ms_tracks_consecutive_closure():
    ears = [0.30, 0.08, 0.08, 0.08, 0.30]
    timestamps = [0, 1000, 1600, 2400, 2500]
    extractor = FeatureExtractor(calibrate=False, smoothing=False)
    frames = [extractor.process_frame(lm, ts) for lm, ts, _ in _synthetic_frames(ears, timestamps)]
    assert frames[1].closedDurationMs == 0
    assert frames[2].closedDurationMs == 600
    assert frames[3].closedDurationMs == 1400
    assert frames[4].closedDurationMs == 0


def test_iou_and_drop_frame_resets_closure():
    assert bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert bbox_iou([0, 0, 10, 10], [10, 0, 20, 10]) == pytest.approx(0.0)
    assert bbox_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)

    extractor = FeatureExtractor(calibrate=False, smoothing=False)
    closed = project(build_face_state(0.08, 0.2), np.eye(3), 640, 480)
    open_ = project(build_face_state(0.30, 0.2), np.eye(3), 640, 480)
    extractor.process_frame(closed, 0, [100, 100, 200, 200])
    frame = extractor.process_frame(closed, 100, [100, 100, 200, 200])
    assert frame.dropped is False and frame.closedDurationMs == 100
    dropped = extractor.process_frame(open_, 200, [900, 600, 1000, 700])
    assert dropped.dropped is True
    assert dropped.closedDurationMs == 0
    resumed = extractor.process_frame(open_, 300, [900, 600, 1000, 700])
    assert resumed.dropped is False


def test_one_euro_filter_smooths_noise_and_converges():
    rng = np.random.default_rng(7)
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    raw_low, filtered_low = [], []
    for i in range(60):
        value = 0.30 + float(rng.normal(0, 0.08))
        raw_low.append(value)
        filtered_low.append(filt.filter(value, i / 15.0))
    assert np.std(filtered_low[10:]) < np.std(raw_low[10:])
    for i in range(60, 120):
        filtered_low.append(filt.filter(0.60, i / 15.0))
    assert filtered_low[-1] == pytest.approx(0.60, abs=0.05)


def test_calibration_threshold_clamped():
    extractor = FeatureExtractor(calibrate=True, smoothing=False)
    timestamps = [i * 66 for i in range(300)]
    frames = [extractor.process_frame(lm, ts) for lm, ts, _ in _synthetic_frames([0.30] * 300, timestamps)]
    assert 0.12 <= extractor.ear_threshold <= 0.22
    assert extractor.ear_threshold == pytest.approx(0.165, abs=0.005)
    assert frames[-1].earThreshold == extractor.ear_threshold


def test_head_pose_recovers_known_pitch():
    rotation = rotation_matrix(30.0, 0.0, 0.0)
    landmarks = project(build_face_state(0.30, 0.2), rotation, 640, 480)
    pose = head_pose(landmarks, 640, 480)
    assert pose is not None
    assert pose["pitch"] == pytest.approx(30.0, abs=3.0)
    assert abs(pose["yaw"]) < 3.0
    assert abs(pose["roll"]) < 3.0
    assert POSE_LANDMARK_IDX == (1, 152, 33, 362, 61, 291)
    assert FACE_3D_MODEL.shape == (6, 3)


def test_distraction_marks_pitch_but_not_fatigue_score():
    extractor = FeatureExtractor(calibrate=False, smoothing=False)
    rotation = rotation_matrix(35.0, 0.0, 0.0)
    landmarks = project(build_face_state(0.30, 0.2), rotation, 640, 480)
    frame = extractor.process_frame(landmarks, 0)
    assert frame.distraction is True
    assert frame.headPose["pitch"] > 25
    # 低头本身不产生闭眼/哈欠特征，疲劳判级不应因低头单独变高（在 test_rules 中验证）
    assert frame.perclos30s == 0.0
    assert frame.closedDurationMs == 0
