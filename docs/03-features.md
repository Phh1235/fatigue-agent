# 03 · 特征与视觉链路设计（含上游对照）

本项目不是把 Android + C++ 的「弱疲劳提示 App」移植成 Python，而是用纯 Python 重建
「关键点 → 量化特征 → 疲劳事件 → 决策表判级 → LangGraph 处置 → 报告 → 问答」的完整闭环。
本文说明特征定义、索引、公式、标定方式、合成数据生成方式，以及与上游源码的事实对照。

## 1. 数据链路

```
关键点源(landmarks[T,468,3] + timestamps_ms + face_bbox)
  └─ app/vision/landmarks.py
       ├─ ReplayLandmarkSource    读取 data/fixtures/*.npz（默认，离线可复现）
       ├─ SyntheticLandmarkSource 运行时合成（fixture 缺失时的兜底）
       └─ MediaPipeLandmarkSource 真实摄像头/视频适配器（可选依赖，未在本机验证）
  └─ app/vision/extractor.py   FeatureExtractor：逐帧 → FeatureFrame
       └─ app/features.py        纯函数：EAR / MAR / PERCLOS / 闭眼时长 / 哈欠 / 头姿 / 1€ 滤波 / IoU
  └─ app/services/event_service.py  特征载荷 → 事件 → config/risk_rules.yaml 判级 → LangGraph 处置
```

设计取舍：**特征计算是纯函数 + 显式时间戳**，不依赖帧率、不依赖摄像头；因此回放、合成、
真实视频三种数据源共用同一条特征与判级链路，单元测试可以对任意一帧做手算断言。

## 2. EAR（眼睛纵横比）

左右眼各取 6 个关键点（MediaPipe FaceMesh 索引）：

| 眼睛 | 索引顺序 p1..p6 |
| --- | --- |
| 左眼 | 362, 385, 387, 263, 373, 380 |
| 右眼 | 33, 160, 158, 133, 153, 144 |

```
EAR = ( |p2 - p6| + |p3 - p5| ) / ( 2 * |p1 - p4| )
```

- `p1` 是眼外角、`p4` 是眼内角，两个垂直对 `(p2,p6)`、`(p3,p5)` 取平均后除以眼宽的两倍；
- 左、右眼分别计算后再取平均得到 `ear`，同时输出 `earLeft`、`earRight`；
- 张眼约 0.25–0.35，闭眼约 0.05–0.10（本项目的合成/回放数据，非论文级标定值）。

**左右眼命名说明（重要）**：上游 C++ 源码 `landmark.cpp` 中 `leftLandmark` 使用 33 组、
`rightLandmark` 使用 362 组，与 MediaPipe/解剖学命名相反；而 `face.cpp` 的
`FACEMESH_LEFT_EYE` 又与 MediaPipe 一致（362 组，即画面左侧的眼睛）。本项目统一采用
**标准命名**：左眼 = 362 组、右眼 = 33 组，并用单测固定索引顺序。上游的相反命名不沿用，
避免与特征/报告语义混淆。

**闭眼阈值与标定**：默认 EAR 阈值 0.18；`calibrate=true` 时用前 300 帧的 EAR 中位数 ×0.55
作为个体化阈值，并钳制在 0.12–0.22，避免把「天生眼睛小/大」的驾驶员误判。

## 3. MAR（嘴部纵横比）与哈欠

```
MAR = ( |p13 - p14| + |p61 - p291| ) / ( 2 * |p234 - p454| )
```

- 上半唇/下半唇 `13, 14`，嘴角 `61, 291`，脸宽 `234, 454` 用作归一化分母，因此 MAR 与镜头距离无关；
- 正常说话/静息 MAR < 0.3；哈欠形变 MAR > 0.6；
- `yawnCount60s`：MAR > 0.6 **且持续 > 1.5s** 记 1 次哈欠，在 60s 时间窗内滑动计数，
  短促张嘴不计次，避免把说话/咀嚼误判为哈欠。

## 4. PERCLOS（闭眼时间占比，按时间戳计算）

```
PERCLOS(window) = 窗口内闭眼帧覆盖时长 / 窗口总时长
```

实现上不假设 30fps，也不用「帧数 × 固定帧长」，而是：

1. 每帧记录时间戳 `t_i` 与是否闭眼 `closed_i`；
2. 对 30s / 60s 窗口，从当前帧向前回溯，把每一帧的「闭眼持续区间」与窗口求交后累加；
3. 数据缺失（IoU < 0.3 丢帧）造成的长空洞不会伪装成闭眼（丢帧会重置连续闭眼计数）。

因此 `perclos30s`、`perclos60s` 对非等距采样、掉帧、低帧率都成立；单测用稀疏时间戳做了手算断言。

## 5. 连续闭眼时长 closedDurationMs

- 从第一次 `closed=true` 的帧开始累计到当前帧的时间差（毫秒）；
- 睁眼帧或人脸框 IoU < 0.3 的丢帧都会把计数重置为 0；
- 输出 0–60000ms（schema 上限 60s）；
- 下游决策表的 high 阈值默认 3000ms（约等于「持续闭眼 3 秒」），比上游的「120 帧」不受帧率影响。

## 6. 头部姿态（低头/分心）

6 个 2D 关键点：鼻尖 1、下巴 152、左眼外角 33、右眼外角 362、左嘴角 61、右嘴角 291，
与 `features.py` 中的 3D 通用人脸模型常量（单位 mm）一一对应：

```
solvePnP(3D 点, 2D 点, 焦距 ≈ 图像宽度, 主点 = 图像中心)
  → 旋转向量
  → Rodrigues  → 旋转矩阵
  → RQDecomp3x3 → 欧拉角（pitch / yaw / roll）
```

- `pitch > 25°` 且视线向下 → 标记 `distraction=true`（低头分心）；
- 低头分心**不单独把疲劳等级升到 high**：分心与疲劳是两类风险，规则表只在「市区低速 + 分心」时
  做提级修正（见 `config/risk_rules.yaml` 的 `context_adjust`）；
- 本机实测：合成数据 gt pitch=30° 时恢复 30.0°，误差 < 0.1°（无噪声）；`SOLVEPNP_ITERATIVE`
  在近正面小噪声下会出现镜像解跳变，因此改用 `SOLVEPNP_SQPNP`（无则该常量回退 ITERATIVE）。

## 7. OneEuro 平滑与判定口径

- `OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)` 对 `ear`、`mar`、`pitch` 做平滑，
  用于**展示曲线**与头姿去抖；
- **阈值判定使用未滤波的原始 EAR/MAR**（闭眼、PERCLOS、哈欠），避免滤波相位滞后把 800ms 的
  眨眼量短或把哈欠起始推迟；这个口径在 `FeatureExtractor` 中显式分离并写进文档，便于复现。

## 8. 人脸框抖动门控（IoU）

相邻帧人脸框 IoU < 0.3 视为「人脸丢失/切换」，该帧标记 `dropped=true` 并重置连续闭眼计数，
不参与 PERCLOS 的闭眼累计。用于抑制摄像头抖动或误检造成的假闭眼。

## 9. 合成 fixtures（确定性、无第三方数据）

`scripts/gen_fixtures.py` 生成 4 个场景，每个 300 帧、15fps、时长 20s，
结构为 `landmarks[T,468,3] float32 + timestamps_ms int64 + face_bbox[T,4] float32`：

| 场景 | 设计 |
| --- | --- |
| normal | EAR≈0.30、MAR≈0.20、头姿 ±3°，3 次/分轻眨眼（约 133ms） |
| blink | 每 5s 一次 800ms 的闭眼（EAR 下探 0.08） |
| yawn | 第 5/10/15s 各一次哈欠：MAR≈0.75 持续 2s，pitch +10° |
| head_down | 第 6–14s 低头 30° 持续 8s，EAR 保持正常 |

关键点由 `app/vision/synthetic.py` 用三维人脸模型 + 针孔投影生成（焦距=图宽、640×480、
相机距离 600mm、每点 0.35mm 噪声），因此投影后的 2D 几何与真实 FaceMesh 的坐标约定一致
（x 向右、y 向下、z 远离相机），solvePnP 能恢复预设角度。

实测（`/features/replay`，300 帧）：

| 场景 | maxPerclos30s | maxClosedDurationMs | maxYawnCount60s | maxPitch |
| --- | --- | --- | --- | --- |
| normal | 0.0197 | 134 | 0 | 1.65° |
| blink | 0.2549 | 800 | 0 | 1.62° |
| yawn | 0 | 0 | 3 | 11.64° |
| head_down | 0 | 0 | 0 | 31.13°（distraction=true） |

## 10. 与上游源码的事实对照

上游项目（只读参考，未修改）：`D:\Miscellaneous\比赛\Agent改造包\02_驾驶疲劳风险处置Agent\源文件\fatiguedriving\`。

| 维度 | 上游实现（已核对源码） | 本项目 |
| --- | --- | --- |
| 疲劳判据 | 眼睛裁剪 71×71 区域二值化，闭眼像素 > 5px 视为闭眼，连续 120 帧触发提示 | 归一化 EAR（双眼）+ 时间窗 PERCLOS + 连续闭眼毫秒数 |
| 数据回传 | `myMethod(String)` 每帧回传到前端 `"open"` / `"close"` 字符串状态 | 结构化事件（16 个量化特征 + 上下文）落库并参与判级 |
| 量化特征 | 无（无 EAR/MAR/PERCLOS 等量化输出） | EAR/MAR/双 PERCLOS/闭眼时长/哈欠次数/头姿/视线偏移 |
| 头部姿态 | 无姿态估计（零参考） | 6 点 solvePnP + Rodrigues + RQDecomp3x3 的 pitch/yaw/roll |
| 事件与处置 | 无结构化事件、无处置闭环、无报告、无问答 | 事件 → YAML 判级 → LangGraph 双图处置 → 报告 → 问答闭环 |
| 时间处理 | 「120 帧」按帧计数，无时间戳/帧率假设 | 全部按毫秒时间戳计算，与帧率无关 |
| 漏检处理 | 人脸丢失时计数清零 | IoU<0.3 丢帧 + 重置连续闭眼计数，PERCLOS 按时间覆盖 |
| 车辆数据 | `CarData` 16 字段，`currentSpeed` 为 String 且上游未使用 | 上下文 speed/continuousDriveMin/localTime/roadType/weather 参与判级修正 |
| 命名 | `left`/`right` 眼与 MediaPipe 相反 | 统一标准命名（左眼=362 组） |

需要注意的诚实边界：

- 上游是「弱疲劳提示」的 Android Demo（C++ 原生实现），**不是**本文档所述的量化特征系统；
  本项目是重建而非移植，代码、数据结构、判级逻辑全部新写。
- 本项目**没有**用 NTHU-DDD / YawDD 等真实视频训练或测量精度，**不训练任何模型**，
  不声称论文级准确率；合成/回放数据用于验证特征与链路正确性，真实摄像头接入需要
  `requirements-vision.txt` 中的可选依赖和对应模型文件。
- `MediaPipeLandmarkSource` 已按 MediaPipe 1.x Tasks API 编写（`FaceLandmarker`），但本机
  venv **未安装 mediapipe**（实测 `ModuleNotFoundError`），因此真实视频链路未经实测；
  回放/合成链路不依赖它，可独立运行。旧版 `solutions.face_mesh` 接口若存在也会被适配，
  否则明确抛出 `RuntimeError` 提示安装可选依赖。
