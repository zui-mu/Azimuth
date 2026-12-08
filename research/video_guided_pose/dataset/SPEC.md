---
id: azimuth/research/video_guided_pose/dataset
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/dataset/]
---

# L4 与 L5 数据

## 职责（Responsibility）

制作并核验许可开发姿态的固定六视角数据，归属 [研究入口](../SPEC.md)。

## 对外公开入口（Public Surface）

`inventory`、`prepare` 和 `verify`。`load_observation` 与 `load_supervision` 分开读取。 见 [复跑说明](README.md)。

L5 使用 `preflight`、`compile-l5` 和带 `--protocol` 的 `verify`。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

复用 E1 绑定、E2 相机和 E3 冻结 DWPose/G1。旧冻结物理包仅用于开发资产认证。

## 数据契约与不变量（Data Contract & Invariants）

同一 CAD 和中性人体。四拟合帧为 0024/0054/0084/0114，0099/0143 同姿留出仅供评分。运行时保存四帧 133 点、三角化和 G1。独立监督保存六视角可见性、55 关节和 10,475 顶点。相机、图像、姿态、许可用途和谱系绑定哈希。

## 关键取舍与已知边界（Decisions & Known Limits）

同谱系只计一次。四个训练谱系完成 G1 后才能短训。撑桌固定回归和四姿训练均标为已见。

每姿绑定原 CAD、有限三角面、人体模板、四拟合帧和两评分帧。训练与验证进程只打开开发家具。
独立制作入口只打开第四件家具，提交含哈希的封存收据。就绪门仅核查独立收据和分母。
已见、重复谱系、错配资产和缺少冻结证书的记录按分区规则排除。
候选改变分区时重编或重绑监督元数据并重新计算哈希，随后重验六视角、源证书与运行时绑定。
数据验收分别留存接触或可复核三维占位证据、祖先与镜像距离、帧观测和固定线程 G1 复跑结果。
