---
id: azimuth/research/video_guided_pose/model
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/model/]
---

# L4 model

## 职责（Responsibility）

由已标定观测、G1 和有限 CAD 预测指定人体的根与身体旋转增量，归属 [研究入口](../SPEC.md)。

## 对外公开入口（Public Surface）

`python -m video_guided_pose.model predict`，独立加载 checkpoint 和运行时包。`predict_coarse` 返回原生姿态、平移、增量及家具系网格。 见 [复跑说明](README.md)。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

只依赖运行时数据、BodyModel 和 igl 最近点。推理不读取真值、意图、证书或留出帧。

## 数据契约与不变量（Data Contract & Invariants）

四视角内的 12 个可靠映射点按置信度汇聚，余下 121 点保留供诊断。根朝向在家具系左乘，局部索引 1–21 在原生系右乘，平移一次换轴。索引 22–54 逐值拷贝。零增量复现 G1。

## 关键取舍与已知边界（Decisions & Known Limits）

三层骨架双向传播。输入不含姿态身份特征。体型、尺度、骨长、蒙皮和拓扑固定。

L5 `predict-l5` 通过 /2 checkpoint 校验人体模板、55 关节父子关系和特征契约。
每次推理核对该姿的 CAD、有限面、相机和 G1 哈希。checkpoint 的开发家具身份用于追溯。
L4 `predict` 继续使用 /1 的单 CAD 校验。
