# 肩、肘、腕的单图定位与多视角核验

沿用几何融合试训的动作划分与机位，使用 24 个训练姿态在 48 个机位的 1,152 张 RGB 图像。在 6 个留出姿态和 12 个留出机位的 72 张图像上评分。图像大小统一为 192×144。训练 1,200 步，每批 12 图，固定种子 2026。第 1,200 步权重用于下文比较。

定位模型从单张照片预测左右肩、肘、腕的六张热图，以及每个点的可见性置信度。训练标签来自 Blender 参考姿态的 SMPL-X 内部关节投影。以椅子和骨骼几何估计可见性，遮挡点权重为可见点的 0.15 倍。使用 AdamW、学习率 0.001、权重衰减 0.001，损失为热图 KL 散度和权重为 0.2 的可见性损失。

| 同一批留出观测 | 旧几何试训模型 | 单图定位模型 | 训练平均坐姿 |
|---|---:|---:|---:|
| 357 个可见图点的二维误差 | 16.08 px | 7.72 px | 5.42 px |
| 140 个可评分关节的三角化三维误差 | 289.50 mm | 130.99 mm | 106.70 mm |

两个模型使用相同图片、关节和评分范围。训练步数、模型结构、损失和热图解码方式均不同，降幅反映整套设置变化。三维评分范围要求参考几何至少有两个可用视角。计算预测时使用预测置信度和相机标定，门限为 0.5。缺失预测计入平均姿态回退。本轮 140 个可评分关节都有可用预测，真实投影点在相同范围上三角化的平均误差为 0.0113 mm。

| 部位 | 可见点数 | 二维误差 px | 均值投影误差 px | 可评分三维点数 | 三维误差 mm | 均值姿态误差 mm |
|---|---:|---:|---:|---:|---:|---:|
| 左肩 | 60 | 5.73 | 0.69 | 24 | 86.04 | 13.72 |
| 右肩 | 67 | 5.41 | 0.65 | 24 | 90.36 | 13.41 |
| 左肘 | 53 | 10.02 | 6.56 | 24 | 161.83 | 125.19 |
| 右肘 | 59 | 8.22 | 4.80 | 24 | 153.34 | 93.04 |
| 左腕 | 50 | 8.55 | 11.45 | 20 | 166.36 | 226.03 |
| 右腕 | 68 | 8.90 | 9.54 | 24 | 133.93 | 188.74 |

固定相机后循环调换动作照片。在换图前后共同可见的 339 个点上，换入图的预测对所换入动作误差为 7.43 px，对原动作误差为 10.00 px。参考位置至少移动 2 px 的 188 个点中，157 个预测移向和参考一致的方向。双腕均优于平均坐姿。肩部在现有动作里的位置变化小，均值投影误差约 0.7 px。双肩和双肘的定位仍使六点总体高于均值。

图中按参考关节位移选取示例 `pilot_009` 与 `seated_018`。两行用同一组相机，上排双手靠近腿部，下排手臂抬起。叠加图和选图依据见下方，点只来自两种姿态的共同可见范围。

[二维对照图](results/landmark_comparison.png) · [选图记录](results/landmark_comparison_selection.json) · [完整逐关节评估](results/evaluation.json) · [训练曲线](results/curve.json)

从项目 `code` 目录复跑。使用具备 NumPy、Pillow 和 PyTorch 的 Python 环境。

```powershell
$plan = '..\outputs\training\geometry_fusion_pilot\pilot_protocol.json'
python -m azimuth.training.upper_body_study train --project .. --plan $plan --output ..\outputs\training\upper_body_replay
```

按相同配置追加 `--resume` 可从最近一次保存的训练状态继续。已有权重支持单张照片预测，结果包含归一化位置、原图像素位置与可见性置信度。

```powershell
$weights = '..\outputs\training\upper_body_landmark_study\results\weights.pt'
$image = '..\data\training\multiview_poses_v1\views\pilot_009\view_078.png'
python -m azimuth.training.upper_body_study predict --weights $weights --image $image --output ..\outputs\training\upper_body_prediction.json
```

本轮使用现有合成开发划分。进入 SMPL-X 姿态网络的验收目标仍是让六点三维误差低于训练均值，并在留出动作上通过换图对照。
