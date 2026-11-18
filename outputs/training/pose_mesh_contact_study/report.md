# 三视角姿态融合与网格接触训练

第 4 步沿用单图上肢定位权重，每个机位先得到六个关节点及置信度，再利用相机标定把观察转换为椅子坐标中的视线。融合网络结合视线和训练平均姿态，输出 69 个 SMPL-X 参数。训练从 24 个动作和 48 个机位抽取三张照片，每步 6 个动作共享同一组三机位，共训练 1,800 步。

开发验收使用 6 个留出姿态和 4 组验证机位。第 150 步是合格检查点中关节误差最低的一份。正确 RGB 的 13 关节误差为 35.12 mm，训练平均坐姿为 59.84 mm，保留机位换图后为 64.14 mm。阶段 5 使用这个检查点。选取过程基于开发集，最终留出评估随所有训练结束后运行。

第 5 步三组均从阶段 4 的第 150 步权重出发，以同一 AdamW 配置、新建的优化器和相同抽样顺序进行 600 步训练，学习率 0.0003。训练权重按预先固定的第 600 步对比。

| 训练组 | 姿态参数与关节 | 网格顶点 | 椅子和地面穿透 | 座面和脚底接触 |
|---|---|---|---|---|
| 姿态 | 是 |  |  |  |
| 网格 | 是 | 0.25 |  |  |
| 网格＋接触 | 是 | 0.25 | 各 0.12 | 各 0.06 |

网格顶点项采用 50 mm 尺度的 SmoothL1。物理项以 10 mm 归一化后计算平方误差。反向传播使用 1,378 个顶点，包括全部目标接触区域和分布于全身的采样点。接触监督在参考网格相应区域接近座面或地面时激活，参考间隙区间为 −0.1 至 8 mm。最终评分用 10,475 个顶点和完整三角面。评分的接触区间为 −0.1 至 5 mm，穿地案例使用超过 0.1 mm 的深度阈值。椅子相交采用向内收 0.1 mm 的碰撞盒检查。

| 6 个留出姿态 × 4 组机位 | 13 关节误差 mm | 错图时的关节误差 mm | 平均网格顶点误差 mm | 椅子相交组数 | 穿地组数 | 最大穿地 mm |
|---|---:|---:|---:|---:|---:|---:|
| 第 4 步冻结 | 39.38 | 70.42 | 53.52 | 0/24 | 15/24 | 1.66 |
| 追加训练，姿态 | 43.47 | 73.82 | 58.11 | 3/24 | 16/24 | 3.01 |
| 追加训练，网格 | 43.39 | 73.89 | 58.06 | 3/24 | 14/24 | 4.21 |
| 追加训练，网格＋接触 | 43.33 | 73.82 | 57.86 | 0/24 | 4/24 | 0.64 |

留出集的训练平均坐姿误差为 60.52 mm。相同训练预算下，加入网格和接触损失后的关节误差与姿态组接近，椅子相交从 3 组降至 0 组，穿地从 16 组降至 4 组。参考应接触的 96 个脚底部位中，接触组的 90 个通过间隙检查，姿态组为 53 个，第 4 步权重为 64 个。脚底平均间隙误差由姿态组的 1.00 mm 降至 0.42 mm。相对第 4 步冻结权重，追加训练的接触组穿地减少，关节误差增加约 3.95 mm，平均顶点误差增加约 4.34 mm。这两份权重分别适合优先观察姿态精度和接触表现。

留出结果使用历史数据集的测试姿态与 4 组互不重叠的测试三机位，并包含相同体型与同一硬椅。24 组是 6 个姿态在不同视角下的重复观测。剩余穿地与抽样覆盖之外的接触仍待验证。

[完整逐例评估](results/evaluation.json) · [固定评估机位](assessment_plan.json) · [输入与预测对照](results/demo/comparison.png) · [接触组 Blender 场景](results/demo/mesh_contact/scene.blend)

在项目 `code` 目录运行。Python 环境使用 PyTorch、NumPy、Pillow。

```powershell
$locator = '..\outputs\training\upper_body_landmark_study\results\weights.pt'
$plan = '..\outputs\training\geometry_fusion_pilot\pilot_protocol.json'
$assessment = '..\outputs\training\pose_mesh_contact_study\assessment_plan.json'
python -m azimuth.training.phase45_study train --project .. --locator $locator --plan $plan --assessment $assessment --output ..\outputs\training\phase45_replay
```

使用相同设置加上 `--resume` 从各阶段保存的训练状态恢复。独立预测使用三张照片、相机标定及两个模型权重。

```powershell
$study = '..\outputs\training\pose_mesh_contact_study\results'
python -m azimuth.training.phase45_study predict --project .. --locator $locator --case "$study/demo/input" --weights "$study/mesh_contact/weights.pt" --output ..\outputs\training\phase45_prediction
```
