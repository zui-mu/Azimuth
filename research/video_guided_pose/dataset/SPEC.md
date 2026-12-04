---
id: azimuth/research/video_guided_pose/dataset
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/dataset/]
---

# L4 dataset

## 职责（Responsibility）

制作并核验许可开发姿态的固定六视角数据，归属 [研究入口](../SPEC.md)。

## 对外公开入口（Public Surface）

`inventory`、`prepare` 和 `verify`。`load_observation` 与 `load_supervision` 分开读取。 见 [复跑说明](README.md)。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

复用 E1 绑定、E2 相机和 E3 冻结 DWPose/G1。旧冻结物理包仅用于开发资产认证。

## 数据契约与不变量（Data Contract & Invariants）

同一 CAD 和中性人体。四拟合帧为 0024/0054/0084/0114，0099/0143 同姿留出仅供评分。运行时保存四帧 133 点、三角化和 G1。独立监督保存六视角可见性、55 关节和 10,475 顶点。相机、图像、姿态、许可用途和谱系绑定哈希。

## 关键取舍与已知边界（Decisions & Known Limits）

同谱系只计一次。四个训练谱系完成 G1 后才能短训。撑桌固定回归和四姿训练均标为已见。
