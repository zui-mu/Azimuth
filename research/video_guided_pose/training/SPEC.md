---
id: azimuth/research/video_guided_pose/training
parent: azimuth/research/video_guided_pose
status: prototype
owns: [research/video_guided_pose/training/]
---

# L4 训练与 L5 预检

## 职责（Responsibility）

实施四姿整批短训、独立重载验收和未经精修的指标对照，归属 [研究入口](../SPEC.md)。

## 对外公开入口（Public Surface）

`python -m video_guided_pose.training fit|evaluate`。`training.physics` 在独立的冻结验收环境输出原网格证据。 见 [复跑说明](README.md)。

`python -m video_guided_pose.training verify-protocol` 核验 L5 预检及正式实验的启动条件。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

训练读取四个已见谱系的监督。评分消费已封存姿态。权重留本地，正式入口保持冻结。

## 数据契约与不变量（Data Contract & Invariants）

CPU FP32，AdamW 3e-4，种子 1701，20 步冒烟计入最多 300 个有效更新，训练墙时上限 30 分钟。逐步记录双头梯度及分项损失。G1、零增量和 N1 按同一真值评分。物理、重建和 Blender 回读各自出账。

L5 使用 20/6/6 独立底姿和 G1/N1/N2 配对。N1 和 N2 使用相同初始化、样本序列和可兑现更新上限。每臂最多 1,000 步，先按前 100 步估时并计入预算。总预算 6 小时，两臂各至多 2 小时，保留 2 小时评分与归档。
验证集按根位置与绝对 55 关节误差的相对 G1 归一化均值选权，同分取更早步。冻结权重、评分和后处理后独立集揭晓一次。

## 关键取舍与已知边界（Decisions & Known Limits）

四姿用于验证接线与记忆。正式泛化另设独立底姿和家具划分。

预检权重的步数为零。N2 的关联像素偏移、单视角缺失和置信扰动重建 G1 后单列记录。
正式两臂训练和独立揭晓需要单独授权。P5D 适配器的共用接触图由 G1 和原 CAD 生成。
同预算后处理沿用冻结验收的单线程物理解码、1 起点、8 轮和 30 秒软预算。粗摆和后处理分栏，缺测计入登记分母。
