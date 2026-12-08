---
id: azimuth/research/video_guided_pose/observations
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/observations/]
---
# E3 二维人体观测

## 职责（Responsibility）

按 [研究入口](../SPEC.md) 为合成同姿对照建立理想投影 G0 和检测观测 G1。

## 对外公开入口（Public Surface）

- `observations.npz` 和 `observations.json` 记录像素、权重、有效掩码、原生检测及其帧与相机身份。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- G1 只对已标定 RGB 调用冻结 CPU DWPose，权重按 Unified v1 清单核验。
- 真值和留出视角在独立评分目录。G0 投影由夹具生成器生产。

## 数据契约与不变量（Data Contract & Invariants）

- 记录 133 个原生检测点，拟合采用 12 个约定身体站点，置信度至少 0.30。原图坐标与原裁剪框随观测保存。
- 无效像素用掩码屏蔽，三维未观测值保持缺失。
- 观测加载默认要求四个唯一相机。标准三视图研究入口显式要求三个唯一相机，沿用同一原像素、点序和有效性契约。

## 关键取舍与已知边界（Decisions & Known Limits）

- 检测点与 SMPL-X 内部关节有解剖偏差。脚跟、趾、指根只作为诊断。
