---
id: azimuth/research/video_guided_pose/geometry
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/geometry/]
---
# E3 首次几何粗摆

## 职责（Responsibility）

按 [研究入口](../SPEC.md) 从已标定观测恢复指定人体的第一份原生姿态，并作 G0/G1 配对测量。

## 对外公开入口（Public Surface）

- `geometry-compare` 生成同姿夹具、两臂初姿、独立回读和留出评分。
- `geometry-fit` 只消费拟合观测及模板，单独复跑一臂。
- `geometry-handoff` 核对已封存 G1，输出末端诊断和绑定人体回读。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 复用 Azimuth 的三角化、纯图像拟合和固定中性人体前向。评分侧独占真值和留出帧。

## 数据契约与不变量（Data Contract & Invariants）

- 四视图拟合，一视图留出。最小视差 2.5°，内点重投影窗 9 px，拟合迭代上限沿用 30/80。
- 输出家具系关节/网格和原生姿态 NPZ。体型、骨长、拓扑、尺度固定，回读不重复应用 E1 的样件放置。

## 关键取舍与已知边界（Decisions & Known Limits）

- 理想同名点需全部可三角化，中位误差小于 1 mm。整身误差和 G1 缺点独立报告。
- 本轮交付首次几何姿态，物理精修和真实视频配准由后续阶段负责。
- 末端诊断从四帧缓存计算，保留点义、视角、视差及残差。它与 G1 拟合分离。
