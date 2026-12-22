# 四个自训练模型：结构、参数量、来源与训练关系

| 推理资产 | 训练源码 | 检查点 SHA-256 | 推理/训练共享定义 |
|---|---|---|---|
| `local.pt` 726,327 B | `azimuth-stage1-geometric-20261124T085008-0600/stage1.py` | `c74fa3b275f9ea84bbef1a77293bdbb9cdd26e6e0f93da518fddc0b2b941b474` | `azimuth.prediction.unified._core.local_calibration.ResidualModel` |
| `regress900.pt` 4,991,171 B | `azimuth-upper-20261125T005937-0600/run_upper.py` | `b016cdfe0aec36228da304d2b0766f367de6409119038e967f01aa6d48f0837f` | `azimuth.prediction.unified._core.upper_model.UpperPose` |
| `gate_240.pt` 3,192 B | `azimuth-upper-mirror-20261125T022132-0600/gate_training/train_mirror_gate.py` | `b00ebb5f4af91cb4b42c3b18127a3838fae1f1d77af7b009307dd8064a6158a8` | `azimuth.prediction.unified._core.mirror_gate.DistanceGate` |
| `decoder_30.pt` 53,559 B | `azimuth-upper-rail-forward-20261125T061138-0600/train_forward.py` | `7c287b6d069f08bad3f2fbafcbd9276047c10e8c58e4ea10452db7f7722b7454` | `azimuth.prediction.unified._core.forward_rail.ForwardRailTargets` |

## 1. Local Correction

- 结构：`ResidualModel(mode)`，输入 211 维几何特征；`Linear(211,96) → LayerNorm(96) → SiLU → Linear(96,96) → SiLU → Linear(96,43)`。
- 参数量：34,027（固定词表：`network.0/2/4` weight/bias + `network.1` LayerNorm weight/bias）。
- 输出：43 维原始修正拆成足点 12、手部 24、掌法向 6、骨盆 1；经有界范数与可选局部基旋转后加在常数值基线；掌法向归一化。
- 来源关系：世界坐标与局部坐标两候选同 seeds/数据/网络，局部组仅在输出端绕足部/掌部基旋转；`local.pt` 为 mode=`local`，step 540，常数由 531 条训练样式拟合。
- 训练与推理共享：`training.models.local_correction` 直接重导出推理 `ResidualModel`、`source_geometry`、`initial_geometry`、`predict_rows`。

## 2. Pose Regression

- 结构：共享推理 `UpperPose(body, state)`：冻结 `StabilityPose` 主干（包含 `base`、脚部/骨盆站姿校正等）+ 两个手臂 `regressors`（`side_hand` 残差头）+ `states` 分类头（rail/thigh/free 三状态 logits）。
- 参数量（`regress900.pt`）：总参数 1,178,772，其中可训练 `regressors.*` + `states.*` 共 24,485，冻结 `backbone.*` 共 1,154,287。
- 训练更新范围：只更新 `regressors` 与 `states`；`backbone`、根平移、脊椎与双腿保持冻结。`ik` 变体额外可训练手臂 IK 分支，但推理正式使用 `regress` 变体。
- 来源关系：从冻结足点 1200 步检查点初始化；1200 步训练，开发 guard/rank 选择 step 900；`regress900.pt` 用于 Unified v1 初始姿态与接触头上游。
- 训练与推理共享：`training.models.pose_regression.TrainableUpperPose` 继承推理 `UpperPose`，只改变 requires_grad 标记，不复制网络结构、参数名或前向公式。

## 3. Contact Gate

- 结构：`DistanceGate(anchors_m, margins_m)`，6 维输入；`confidence = Linear(4,2)` 作用于 `features[2:] - 0.5`，经 tanh 限制在训练间隔的 4% 内修正两个距离边界；`scale` 2 参数学习温度 `margins*(0.12+0.28*sigmoid(scale))`；输出 rail/thigh/free 三 logits（第三类恒为 0），logits 经温度后取 softmax/argmax。
- 参数量：12（`confidence.weight` 8、`confidence.bias` 2、`scale` 2），缓冲区 `anchors_m`/`margins_m` 各 2。
- 训练：240 步 AdamW，lr 0.03，weight decay 0.03，label smoothing 0.04，seed 91423，梯度裁剪 5；active CE + 0.25 inactive CE；训练分布增强（距离/置信度扰动、法向缺失 25%）。
- 开发指标：活动手分类 **47/48 = 97.92%**（混淆矩阵 16/0/0，0/16/0，1/0/15），非活动手误激活 0/48。该指标名称为“活动手接触意图开发分类准确率”，不是系统级交互成功率。
- 来源关系：输入几何特征由冻结 `UpperPose` 上游姿态/SMPL-X 前向、镜像规范与 `GeometryFeatures` 提取；推理与训练共享 `DistanceGate` 与 `support_features`。

## 4. Target Decoder

- 结构：共享推理 `ForwardRailTargets`（继承 `RevisedWristTargets`）：用 `mapping` 网络从 48 维镜像规范特征输出 7 维目标修正；`fwd` 解码腕/肘 IK、扶手避让 SDF、掌面支撑与接触路线；冻结非手臂身体参数。
- 参数量：12,391（`mapping` 线性/LayerNorm 参数）；训练只更新 decoder 参数，冻结 `regress900` 主干和非手臂 49 关节、根平移。
- 来源关系：从零训练反事实的旧 150 步 decoder 出发，按余弦学习率 250 步预算训练并经总体/扶手/大腿/悬空/前臂 8 项开发门槛；推理采用 `decoder_30.pt`。
- 训练与推理共享：`training.models.target_decoder` 直接重导出推理 `ForwardRailTargets`、`RailBoxSDF`、`configure_rail_mesh`；训练损失提取了 `training_loss` 与 15 个显式损失项。

## 训练关系总览

```text
YOLOX + DWPose -> local.pt (几何证据校准)
                       |
        regress900.pt (冻结主干 + 手臂回归/接触状态头)
              /                         \
gate_240.pt (DistanceGate 接触意图)   decoder_30.pt (ForwardRailTargets 腕/扶手目标与避让)
              \                         /
        Geometry Refiner v2 (约束搜索/IK/碰撞接触/回退)
```

所有四份权重均从相同来源历史运行提取，文件本身未修改；权重哈希与原始 manifest 一致。
