"""关键点来源：回放 npz / 确定性合成 / 可选 MediaPipe 真实视频。

三种来源都满足同一接口：迭代产出 `(landmarks[468,3], timestamp_ms, face_bbox[4]|None)`。
默认（离线）只依赖 numpy；MediaPipe 是可选依赖，缺失时构造函数抛 RuntimeError，
不影响回放/合成链路（要求：回放与合成必须独立可跑）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

FrameRecord = tuple[np.ndarray, int, Sequence[float] | None]


class LandmarkSource:
    """关键点来源迭代器基类。"""

    def __iter__(self) -> Iterator[FrameRecord]:  # pragma: no cover - 抽象
        raise NotImplementedError

    def __len__(self) -> int:  # pragma: no cover - 抽象
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - 可选资源释放
        return None

    def __enter__(self) -> "LandmarkSource":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class ReplayLandmarkSource(LandmarkSource):
    """从 data/fixtures/*.npz 回放：landmarks[T,468,3] + timestamps_ms + face_bbox。"""

    def __init__(self, path: str | Path, limit: int | None = None) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"fixture 不存在：{self.path}")
        data = np.load(self.path)
        self._landmarks = np.asarray(data["landmarks"], dtype=np.float64)
        self._timestamps = np.asarray(data["timestamps_ms"], dtype=np.int64)
        self._bbox = np.asarray(data["face_bbox"], dtype=np.float64) if "face_bbox" in data.files else None
        if self._landmarks.ndim != 3 or self._landmarks.shape[1] != 468:
            raise ValueError(f"landmarks 形状非法：{self._landmarks.shape}")
        if len(self._timestamps) != len(self._landmarks):
            raise ValueError("timestamps_ms 与 landmarks 帧数不一致")
        if limit is not None:
            limit = max(0, int(limit))
            self._landmarks = self._landmarks[:limit]
            self._timestamps = self._timestamps[:limit]
            if self._bbox is not None:
                self._bbox = self._bbox[:limit]

    def __len__(self) -> int:
        return int(len(self._landmarks))

    @property
    def scenario(self) -> str:
        return self.path.stem

    def __iter__(self) -> Iterator[FrameRecord]:
        for i in range(len(self)):
            bbox = self._bbox[i] if self._bbox is not None else None
            yield self._landmarks[i], int(self._timestamps[i]), bbox


class SyntheticLandmarkSource(LandmarkSource):
    """确定性合成关键点（与 fixtures 同源生成器），便于无文件演示/测试。"""

    def __init__(self, scenario: str = "normal", frames: int = 300, fps: int = 15) -> None:
        from app.vision.synthetic import generate_scenario

        data = generate_scenario(scenario, frames=frames, fps=fps)
        self._landmarks = data["landmarks"].astype(np.float64)
        self._timestamps = data["timestamps_ms"].astype(np.int64)
        self._bbox = data["face_bbox"].astype(np.float64)
        self.scenario = scenario

    def __len__(self) -> int:
        return int(len(self._landmarks))

    def __iter__(self) -> Iterator[FrameRecord]:
        for i in range(len(self)):
            yield self._landmarks[i], int(self._timestamps[i]), self._bbox[i]


# MediaPipe 新旧 API 差异较大；1.3.0 的 tasks API 以实测为准（见 docs/03-features.md）。
class MediaPipeLandmarkSource(LandmarkSource):
    """可选：用 MediaPipe FaceMesh/FaceLandmarker 从视频/图片抽 468 点。

    说明（诚实边界）：本仓库未用真实视频验证过该路径；MediaPipe 新 API 需要
    `face_landmarker.task` 模型文件，路径由参数传入。缺依赖/缺模型时抛 RuntimeError。
    """

    def __init__(self, video_path: str | Path | None = None, model_path: str | Path | None = None, fps: float = 15.0) -> None:
        try:
            import mediapipe as mp  # type: ignore
        except Exception as exc:  # pragma: no cover - 可选依赖
            raise RuntimeError("未安装 mediapipe，无法使用 MediaPipeLandmarkSource（回放/合成链路不受影响）") from exc
        self._mp = mp
        self.video_path = Path(video_path) if video_path else None
        self.model_path = Path(model_path) if model_path else None
        if self.video_path is None or not self.video_path.exists():
            raise RuntimeError(f"视频文件不存在：{self.video_path}")
        self.fps = float(fps)
        self._frames: list[FrameRecord] = []
        self._load_frames()

    def _load_frames(self) -> None:  # pragma: no cover - 需要真实视频与模型
        mp = self._mp
        import cv2  # type: ignore

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
            self._collect_with_face_mesh(face_mesh, cv2)
            face_mesh.close()
            return
        raise RuntimeError(
            "当前 mediapipe 版本不含 solutions.face_mesh（1.x 起移除旧 solutions API）；"
            "请使用 tasks FaceLandmarker 或固定 mediapipe<1.0，见 docs/03-features.md"
        )

    def _collect_with_face_mesh(self, face_mesh: object, cv2: object) -> None:  # pragma: no cover
        cap = cv2.VideoCapture(str(self.video_path))  # type: ignore[attr-defined]
        frame_index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                height, width = frame.shape[:2]
                result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # type: ignore[attr-defined]
                if result.multi_face_landmarks:
                    pts = np.array(
                        [[lm.x * width, lm.y * height, lm.z * width] for lm in result.multi_face_landmarks[0].landmark],
                        dtype=np.float32,
                    )
                    if pts.shape[0] >= 468:
                        from app.features import compute_face_bbox

                        self._frames.append(
                            (
                                pts.astype(np.float64),
                                int(round(frame_index * 1000.0 / self.fps)),
                                compute_face_bbox(pts, width, height),
                            )
                        )
                frame_index += 1
        finally:
            cap.release()

    def __len__(self) -> int:
        return len(self._frames)

    def __iter__(self) -> Iterator[FrameRecord]:
        return iter(self._frames)
