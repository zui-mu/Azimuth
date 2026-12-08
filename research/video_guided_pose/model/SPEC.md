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
正式 L5 选择权重使用同一 /2 推理入口，训练运行附带臂名、共同状态与选择记录的绑定。用零增量检查模板关节与顶点逐值复现 G1。

### 三视图整身权重

`model.wholebody` 在 G1＋可信轮廓共同首摆上复用骨架残差网络。输入为 22 个节点、3×22 视图特征和 3×8 带有效位的轮廓统计。
根平移在家具系限于 80 mm，根旋转 12°，局部身体旋转 15°。关节掩码只来自多视图三角化、非共线的肢体或躯干方向以及掌足观测。
候选索引为 0、1、2、3、4、5、7、8、16–21，其余保持共同基线。根旋转在家具系左乘，局部旋转在 SMPL-X 原生系右乘。
零输出精确保持原生参数。检查点绑定模板、冻结检测器、骨架及特征契约。整身姿态只用一次同构 SMPL-X 前向解码。

### 五部位轮廓权重

`azimuth-three-view-wholebody-parts/1` 以骨架节点所属部位汇聚三视图轮廓特征，保留原观察旋转掩码与根 80 mm、根旋转 12°、局部旋转 15°。
显式 `wholebody_eval infer` 按 checkpoint 契约读取原版或五部位权重。使用五部位权重时从相同的共用首姿和 RGB 掩码编译部位证据。
