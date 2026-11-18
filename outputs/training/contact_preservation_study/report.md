# 保留姿态的局部接触训练

冻结第 4 步的三视角姿态模型。训练一个小网络，利用左右脚跟和前掌到地面的间隙以及当前关节角度，修正左右膝、踝和前脚掌关节的本地轴角 X 分量。三个部位的限幅分别为 1°、2°、1.5°。由模型输出重新生成整个人体网格。

在 24 个训练姿态和 48 个训练机位上，两组使用同一批次顺序，各训练 600 步。每次使用六个姿态和同一组三相机。AdamW 学习率 0.001，权重衰减 0.001。对照组使用关节误差、网格误差和修正幅度惩罚，接触组增加椅子穿透、地面穿透、座面间隙以及脚底间隙约束，权重分别为 0.4、0.8、0.2、0.6。网格项权重 0.25，修正幅度项权重 0.01。物理损失复用阶段 5 的采样表面与参考接触标记。

开发集的预设验收为关节误差至多增加 0.4 mm，平均顶点误差至多增加 1 mm，椅子相交组数至多持平，穿地组数和脚底平均间隙误差降低。第 600 步接触组通过该验收。两个留出机位评估在训练完成后运行。

第一轮局部接触训练降低了穿地深度，超过 0.1 mm 的穿地组数分别为 16/24 和 8/12。追加一组 600 步训练，允许髋部本地 X 分量各修正不超过 0.45°，输入亦包括左右座面间隙。加入 0.35 mm 的采样地面裕度，以 3 mm 归一化并对不足的高度施加平方损失，权重为 0.2。椅子与座面损失权重分别调整为 0.8 和 0.35。该组合同时改变了可调整部位和损失。追加组通过前述所有条件和座面间隙增量不超过 0.5 mm 的开发验收。后续复核仍使用已查看过的评估机位。

开发集的 6 个姿态和 4 组机位。

| 模型 | 关节误差 mm | 网格误差 mm | 椅子相交 | 穿地超过 0.1 mm | 最大穿地 mm | 合格脚底接触 | 脚底间隙误差 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第 4 步冻结权重 | 35.115 | 47.050 | 0/24 | 14/24 | 0.763 | 71/96 | 0.730 |
| 局部修正，姿态与网格 | 35.114 | 47.049 | 0/24 | 14/24 | 0.797 | 72/96 | 0.735 |
| 局部修正，加接触训练 | 35.108 | 47.047 | 0/24 | 13/24 | 0.445 | 77/96 | 0.629 |
| 局部修正，加入髋部与贴地裕度 | 35.120 | 47.052 | 0/24 | 0/24 | 0.000 | 96/96 | 0.324 |

原评估机位的 24 组输入，用于核对上轮结果和比较局部修正。

| 模型 | 关节误差 mm | 网格误差 mm | 椅子相交 | 穿地超过 0.1 mm | 最大穿地 mm | 合格脚底接触 | 脚底间隙误差 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第 4 步冻结权重 | 39.381 | 53.518 | 0/24 | 15/24 | 1.658 | 64/96 | 0.834 |
| 原第 5 步接触版 | 43.334 | 57.860 | 0/24 | 4/24 | 0.643 | 90/96 | 0.418 |
| 局部修正，姿态与网格 | 39.385 | 53.520 | 0/24 | 15/24 | 1.677 | 65/96 | 0.841 |
| 局部修正，加接触训练 | 39.349 | 53.502 | 0/24 | 16/24 | 0.796 | 67/96 | 0.717 |
| 局部修正，加入髋部与贴地裕度 | 39.348 | 53.501 | 0/24 | 1/24 | 0.137 | 95/96 | 0.397 |

额外机位的 12 组输入，沿用同样的 6 个留出姿态。两组新相机组合与上一轮评估以及本轮训练和开发机位分离。

| 模型 | 关节误差 mm | 网格误差 mm | 椅子相交 | 穿地超过 0.1 mm | 最大穿地 mm | 合格脚底接触 | 脚底间隙误差 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第 4 步冻结权重 | 39.781 | 51.984 | 0/12 | 8/12 | 1.266 | 30/48 | 0.788 |
| 原第 5 步接触版 | 39.112 | 51.387 | 0/12 | 2/12 | 0.570 | 45/48 | 0.546 |
| 局部修正，姿态与网格 | 39.785 | 51.986 | 0/12 | 8/12 | 1.284 | 30/48 | 0.791 |
| 局部修正，加接触训练 | 39.761 | 51.974 | 0/12 | 8/12 | 0.661 | 32/48 | 0.683 |
| 局部修正，加入髋部与贴地裕度 | 39.757 | 51.969 | 0/12 | 0/12 | 0.000 | 48/48 | 0.384 |

含髋部修正组的肩、肘、腕 FK 坐标和整体平移在两批评估均逐值相同。座面接触分别为 48/48 和 24/24，座面间隙误差分别为 0.531 和 0.511 mm。平均顶点误差按全部 10,475 个顶点评分。碰撞采用原有椅子盒体、三角面相交与地面深度。各组共享接触区间 −0.1 至 5 mm。旧划分和额外机位仍使用同一硬椅与 SMPL-X 中性体型，参考姿态的双脚接近地面。

[初次局部修正逐例数据](results/evaluation.json) · [髋部修正与贴地裕度逐例数据](results/hip_clearance/evaluation.json) · [新增机位选择与图像校验](fresh_camera_plan.json) · [同一组三张照片的重建对照](results/demo/comparison.png) · [优化版 Blender 场景](results/demo/hip_clearance/scene.blend)

从项目 `code` 目录复跑，Python 环境包含 PyTorch、NumPy、Pillow。

```powershell
$outputs = '..\outputs\training'
$prior = "$outputs\pose_mesh_contact_study"
$new = "$outputs\contact_preservation_study"
$locator = "$outputs\upper_body_landmark_study\results\weights.pt"
$base = "$prior\results\stage4\selected.pt"
python -m azimuth.training.contact_optimization train --project .. --locator $locator --baseline $base --plan "$outputs/geometry_fusion_pilot/pilot_protocol.json" --regression "$prior/assessment_plan.json" --fresh "$new/fresh_camera_plan.json" --previous "$prior/results/mesh_contact/weights.pt" --output "$outputs/contact_preservation_replay"
python -m azimuth.training.hip_contact_optimization --project .. --locator $locator --baseline $base --plan "$outputs/geometry_fusion_pilot/pilot_protocol.json" --regression "$prior/assessment_plan.json" --fresh "$new/fresh_camera_plan.json" --output "$outputs/hip_contact_replay"
python -m azimuth.training.predict_hip_contact --project .. --locator $locator --baseline $base --weights "$new/results/hip_clearance/weights.pt" --case "$new/results/demo/input" --output "$outputs/contact_preservation_prediction"
```
