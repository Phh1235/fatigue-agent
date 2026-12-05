"""从视频或单张图片提取人脸关键点并输出逐帧特征 CSV（可选视觉依赖）。

依赖（不属于主依赖，未安装时脚本会给出明确提示并退出码 2）：
    pip install -r requirements-vision.txt

合法用法（需要本机有 MediaPipe 模型文件）：
    python scripts/extract_features.py --video demo.mp4 --output out/features.csv --model face_landmarker.task
    python scripts/extract_features.py --image frame.jpg --output out/frame.csv --model face_landmarker.task

说明：
- MediaPipe 1.x 已移除旧版 ``mp.solutions.face_mesh``，只保留 Tasks API，需要显式提供
  ``face_landmarker.task`` 模型文件；本仓库不内置模型，避免把第三方二进制塞进源码。
- 若本机安装了仍带 ``mp.solutions.face_mesh`` 的旧版 MediaPipe，可省略 ``--model``。
- 本项目主链路（fixtures 回放 / 合成关键点 / 判级 / 处置 / 报告 / 评测）不依赖本脚本。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CSV_COLUMNS = [
    "frame",
    "timestampMs",
    "ear",
    "earLeft",
    "earRight",
    "mar",
    "perclos30s",
    "perclos60s",
    "closedDurationMs",
    "yawnCount60s",
    "earThreshold",
    "pitch",
    "yaw",
    "roll",
    "gazeOffsetX",
    "gazeOffsetY",
    "distraction",
    "dropped",
    "faceIou",
]


def _missing_deps() -> list[str]:
    missing = []
    for name in ("cv2", "mediapipe"):
        try:
            __import__(name)
        except Exception:
            missing.append(name)
    return missing


class _LegacyMesh:
    """旧版 MediaPipe solutions.face_mesh 适配器。"""

    def __init__(self, static_image_mode: bool):
        import mediapipe as mp

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def detect(self, rgb_frame):
        result = self._mesh.process(rgb_frame)
        if not result.multi_face_landmarks:
            return None
        height, width = rgb_frame.shape[:2]
        landmarks = result.multi_face_landmarks[0].landmark
        return [(point.x * width, point.y * height, point.z * width) for point in landmarks]

    def close(self) -> None:
        self._mesh.close()


class _TaskLandmarker:
    """MediaPipe 1.x Tasks API 适配器（需要 .task 模型文件）。"""

    def __init__(self, model_path: str, running_mode: str):
        import mediapipe as mp

        base = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=(
                mp.tasks.vision.RunningMode.IMAGE
                if running_mode == "IMAGE"
                else mp.tasks.vision.RunningMode.VIDEO
            ),
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._mode = running_mode

    def detect(self, rgb_frame, timestamp_ms: int | None = None):
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        if self._mode == "VIDEO":
            result = self._landmarker.detect_for_video(image, timestamp_ms or 0)
        else:
            result = self._landmarker.detect(image)
        if not result.face_landmarks:
            return None
        height, width = rgb_frame.shape[:2]
        return [(point.x * width, point.y * height, point.z * width) for point in result.face_landmarks[0]]

    def close(self) -> None:
        self._landmarker.close()


def _create_detector(model_path: str | None, video: bool):
    import mediapipe as mp

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
        print("使用旧版 MediaPipe solutions.face_mesh（未使用 --model）")
        return _LegacyMesh(static_image_mode=not video)
    if not model_path:
        raise SystemExit(
            "当前 MediaPipe 为 Tasks API（1.x），需要显式提供 --model face_landmarker.task 模型文件。\n"
            "本项目不内置模型文件；请从 MediaPipe 官方文档下载后重试，或用 --output 前的 CSV 回放链路演示。"
        )
    print(f"使用 MediaPipe Tasks API，模型: {model_path}")
    return _TaskLandmarker(model_path, "VIDEO" if video else "IMAGE")


def _bbox_from_landmarks(landmarks) -> tuple[float, float, float, float]:
    xs = [point[0] for point in landmarks]
    ys = [point[1] for point in landmarks]
    return (min(xs), min(ys), max(xs), max(ys))


def _iter_frames_video(path: str, max_frames: int):
    import cv2

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise SystemExit(f"无法打开视频: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if fps > 0 else 30.0
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if max_frames and index >= max_frames:
                break
            yield index, 1000.0 * index / fps, frame
            index += 1
    finally:
        capture.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MediaPipe 关键点 -> 逐帧特征 CSV（可选依赖）")
    parser.add_argument("--video", default=None, help="输入视频文件")
    parser.add_argument("--image", default=None, help="输入单张图片")
    parser.add_argument("--output", default="out/features.csv", help="输出 CSV 路径")
    parser.add_argument("--model", default=None, help="MediaPipe 1.x Tasks 模型文件（face_landmarker.task）")
    parser.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0 表示不限制")
    parser.add_argument("--calibrate", action="store_true", help="用前 300 帧中位数标定 EAR 阈值")
    args = parser.parse_args(argv)

    if bool(args.video) == bool(args.image):
        parser.error("必须且只能指定 --video 或 --image 之一")
    target = args.video or args.image
    if not Path(target).exists():
        parser.error(f"文件不存在: {target}")

    missing = _missing_deps()
    if missing:
        print(f"缺少可选依赖: {', '.join(missing)}")
        print("请先安装: pip install -r requirements-vision.txt")
        print("说明：主链路（fixtures 回放、判级、处置、报告、评测）不依赖此脚本，未安装不影响运行。")
        return 2

    from app.features import FeatureExtractor

    video_mode = bool(args.video)
    detector = _create_detector(args.model, video=video_mode)
    extractor = FeatureExtractor(calibrate=args.calibrate)
    rows: list[dict] = []

    def process(index: int, timestamp_ms: float, frame) -> None:
        height, width = frame.shape[:2]
        extractor.image_size = (width, height)
        rgb = frame[:, :, ::-1]
        landmarks = detector.detect(rgb, int(timestamp_ms)) if video_mode else detector.detect(rgb)
        if landmarks is None:
            print(f"  帧 {index}: 未检测到人脸，跳过")
            return
        feature = extractor.process_frame(landmarks, timestamp_ms, _bbox_from_landmarks(landmarks))
        payload = feature.to_dict()
        pose = payload["headPose"]
        gaze = payload["gazeOffset"]
        rows.append(
            {
                "frame": index,
                "timestampMs": payload["timestampMs"],
                "ear": payload["ear"],
                "earLeft": payload["earLeft"],
                "earRight": payload["earRight"],
                "mar": payload["mar"],
                "perclos30s": payload["perclos30s"],
                "perclos60s": payload["perclos60s"],
                "closedDurationMs": payload["closedDurationMs"],
                "yawnCount60s": payload["yawnCount60s"],
                "earThreshold": payload["earThreshold"],
                "pitch": pose["pitch"],
                "yaw": pose["yaw"],
                "roll": pose["roll"],
                "gazeOffsetX": gaze["x"],
                "gazeOffsetY": gaze["y"],
                "distraction": payload["distraction"],
                "dropped": payload["dropped"],
                "faceIou": payload["faceIou"],
            }
        )

    try:
        if video_mode:
            for index, timestamp_ms, frame in _iter_frames_video(args.video, args.max_frames):
                process(index, timestamp_ms, frame)
        else:
            import cv2

            frame = cv2.imread(args.image)
            if frame is None:
                raise SystemExit(f"无法读取图片: {args.image}")
            process(0, 0.0, frame)
    finally:
        detector.close()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if not rows:
        print("没有可用帧（未检测到人脸或输入为空），未写出数据行。")
        return 1
    print(f"已写出 {len(rows)} 行特征到 {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
