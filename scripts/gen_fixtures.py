"""生成确定性回放 fixtures：normal / blink / yawn / head_down 四个 npz。

用法：
    python -m scripts.gen_fixtures [--out data/fixtures]

每个 fixture 300 帧 @15fps（20s），键：landmarks[T,468,3] float32、
timestamps_ms[T] int64、face_bbox[T,4] float32；同时写 manifest.json。
生成器完全确定性（固定 seed），不采集真实视频、不训练模型。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.vision.synthetic import FRAMES, save_fixture, write_manifest  # noqa: E402

SCENARIOS = ("normal", "blink", "yawn", "head_down")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成疲劳检测回放 fixtures")
    parser.add_argument("--out", default=str(ROOT / "data" / "fixtures"), help="输出目录")
    parser.add_argument("--frames", type=int, default=FRAMES, help="帧数（默认 300 = 20s@15fps）")
    args = parser.parse_args(argv)
    out = Path(args.out)
    for scenario in SCENARIOS:
        path = save_fixture(scenario, out)
        print(f"fixture[{scenario}] -> {path} ({path.stat().st_size} bytes)")
    manifest = write_manifest(out)
    print(f"manifest -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
