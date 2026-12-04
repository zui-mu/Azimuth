---
id: azimuth/research/video_guided_pose/training
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/training/]
---

# L4 training

## 职责（Responsibility）

实施四姿整批短训、独立重载验收和未经精修的指标对照，归属 [研究入口](../SPEC.md)。

## 对外公开入口（Public Surface）

`python -m video_guided_pose.training fit|evaluate`。`training.physics` 在独立的冻结验收环境输出原网格证据。 见 [复跑说明](README.md)。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

训练读取四个已见谱系的监督。评分消费已封存姿态。权重留本地，正式入口保持冻结。

## 数据契约与不变量（Data Contract & Invariants）

CPU FP32，AdamW 3e-4，种子 1701，20 步冒烟计入最多 300 个有效更新，训练墙时上限 30 分钟。逐步记录双头梯度及分项损失。G1、零增量和 N1 按同一真值评分。物理、重建和 Blender 回读各自出账。

## 关键取舍与已知边界（Decisions & Known Limits）

四姿用于验证接线与记忆。正式泛化另设独立底姿和家具划分。
