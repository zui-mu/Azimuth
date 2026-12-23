# 课程训练源码使用与验证说明

Course-2 的目标是把原研究项目已有的神经网络成果整理为课程项目中能阅读、配置、运行和复核的独立训练体系，而不是启动新一轮正式训练。`--inspect`、`--dry-run`、`--evaluate` 均不执行真实优化器更新；**不更新参数、不覆盖 checkpoint、不生成新 checkpoint**（Contact Gate 完整训练循环代码已存在，本轮零更新验证实际更新次数为 0）。

## 0. Course-2.1 配置与完整训练控制

- **Contact Gate**：`training/config.py` 读取 `configs/training/contact_gate.yaml`，校验 features/order、seed、train_steps=240、lr=0.03、wd=0.03、label_smoothing=0.04、inactive_weight=0.25、grad clip=5、augmentation 与数据分集计数。完整 `training_loop()` 含 AdamW 构造、前向、损失、反向、梯度裁剪、`optimizer.step()` 调用、开发评价函数及检查点保存/恢复；`--dry-run` 使用 `InterceptingOptimizer` 走完 240 步控制流但不修改参数，并做内存序列化/恢复等价比对和四份 checkpoint 哈希核对。`--fit` 仅在显式 `AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1` 时允许，本轮未执行。输出 `config.meta`、`consumed_fields`、`metadata_only_fields`。
- **Local / Regression / Decoder**：同样读取各自 YAML；实际消费 seed、gradient_clip（Local 还消费 loss_terms，Decoder 消费 loss_weights、checkpoint_step、training_clearance_margin_m、second_palm_ceiling_mm）；其余如 steps/lr/selection 等为 `metadata_only_fields`，不会伪装成已执行训练预算。未知字段被拒绝。
- 训练配置不改变推理模型结构、权重或阈值；不调用 Blind/holdout；不进行真实参数更新。

## 1. 运行环境与目录

- 环境：Python 3.12 Azimuth 环境（使用 PATH 中的 `python` 或显式设置运行解释器；源码不硬编码本机路径）。
- 工作目录：`AzimuthCourse/`。
- 推理共享网络位于 `src/azimuth/prediction/unified/`；训练模块只从 `training/` 导入推理定义，推理从不反向导入 `training/`。
- 训练 CLI 通过 `python -B -m training.<module>` 运行；`training/__init__.py` 仅将本课程 `src/` 放入进程导入路径，不使用历史 outputs 或旧 research 路径。

## 2. 四个训练入口

```powershell
# Contact Gate（DistanceGate）
python -B -m training.train_classifier --inspect
python -B -m training.train_classifier --dry-run
python -B -m training.train_classifier --evaluate

# Local Correction（ResidualModel）
python -B -m training.train_local --inspect
python -B -m training.train_local --dry-run
python -B -m training.train_local --evaluate

# Pose Regression（UpperPose）
python -B -m training.train_regression --inspect
python -B -m training.train_regression --dry-run
python -B -m training.train_regression --evaluate

# Target Decoder（ForwardRailTargets）
python -B -m training.train_decoder --inspect
python -B -m training.train_decoder --dry-run
python -B -m training.train_decoder --evaluate
```

| 命令 | 含义 |
|---|---|
| `--inspect` | 校验 checkpoint 资产身份、参数名/形状/数量、共享网络类、训练配置与数据规模 |
| `--dry-run` | 使用真实网络与提取后的真实损失执行一次或一个批量前向、损失计算、反向与梯度裁剪；报告 `optimizer_steps=0`、参数状态哈希未变 |
| `--evaluate` | 在可获得的冻结开发数据/验证夹具上执行只读评估；Contact Gate 为完整 48 组真实开发集，其余按各自范围如实记录 |

## 3. Contact Gate（优先教学案例）

`configs/training/contact_gate.yaml` 冻结了完整配置：

- `FEATURES = ("rail_second_patch_m","thigh_second_patch_m","valid_patch_fraction","multi_view_palm_confidence","normal_available","canonical_normal_down")`
- `ORDER = ("rail","thigh","free")`
- AdamW / 240 steps / lr 0.03 / wd 0.03 / label_smoothing 0.04 / seed 91423 / grad clip 5
- `L = L_active + 0.25 * L_inactive`
- 训练 8 家族 / 96 组；开发 4 家族 / 48 组；活动手每类训练 32、开发 16；非活动手 0 误激活
- 数据：`training/datasets/contact_gate_data.json`
- 模型：推理 `DistanceGate` 与 `support_features` 被 `training.models.contact_gate` 原样重导出

独立复核：

```powershell
python -B -m training.train_classifier --evaluate
```

预期：`active_confusion = {rail:{rail:16,thigh:0,free:0}, thigh:{rail:0,thigh:16,free:0}, free:{rail:1,thigh:0,free:15}}`，`active_correct=47/48`（97.92%），`inactive_false_activation=0/48`，`optimizer_steps=0`。

## 4. Local Correction

- 模型共享：`ResidualModel`、`source_geometry`、`initial_geometry` 和推理 `predict_rows` 同源。
- 提取损失：`training/losses/local_correction_loss.py` 中的 `difference_loss` 与 `supervision`（足点/手部/掌法向/骨盆高度、垂直脚对损失、掌对损失）。
- 数据辅助：`training/datasets/local_correction_dataset.py` 包含 `reference_geometry`、配对规则 `physical_pairs`/`hand_pairs`、批打包 `batch_with_targets`。
- `--dry-run` 在 8 行确定性几何验证夹具上执行真实 `ResidualModel` + `supervision` 前向/反向，记录 `loss=3.5273`、`gradient_norm=2.8358`、0 更新、参数状态哈希不变。该夹具不是历史验证成绩，真实历史规模见 `docs/datasets.md`。

## 5. Pose Regression

- 共享网络：`TrainableUpperPose` 继承推理 `UpperPose`；真实 checkpoint `regress900.pt` step 900 以 `strict=True` 加载；仅将 `regressors.*`、`states.*` 标记可训练，`backbone` 保持冻结。
- 提取损失：`training/losses/pose_regression_loss.py` 保留原始 `upper_loss` 公式及辅助函数（`modify_rgb`、`perturb_evidence`、`reconstruct_joints`、`project_joints`、`_palm_geometry`、`_rail_geometry`、`_match` 等）。
- 表面接触损失：`training/losses/upper_surface_training.py` 保留历史 `UpperSurfaceContact.loss` 的全部手/前臂/掌/大腿区域惩罚与权重。
- `--dry-run` 使用 `fresh_rest` 真实 RGB 与 `armchair_high` CAD 构造固定 batch（参考姿态取共享网络初始前向的固定值，像素/可见性为零占位），执行真实 `upper_loss` 前向、反向和梯度裁剪；结果：`loss=6.2419`、`gradient_norm=2.1207`、可训练参数 24,485、冻结参数 1,154,287、冻结参数无梯度、0 更新。

## 6. Target Decoder

- 共享网络：`training.models.target_decoder` 重导出推理 `ForwardRailTargets`、`RailBoxSDF`、`MirrorGateInference`、`configure_rail_mesh`；`decoder_30.pt` step 30 以 `strict=True` 加载，非手臂 49 关节与 `regress900` 主干冻结。
- 提取损失：`training/losses/target_decoder_loss.py` 保留 `training_loss` 与 15 项权重（腕/肘/掌接触/表面/整手净空/SDF 缓冲与内部穿透/第二掌区上限/前向避让阀值等）；`wrist_objectives.py`、`rail_objectives.py`、`forward_objectives.py` 保留 `palm_fit`、`rail_palm_ceiling`、`rail_sdf_terms`、`valve_penalty`。
- `--dry-run` 在 `armchair_high` 单批固定扶手态上执行真实共享 decoder + 真实 15 项训练损失前向/反向；结果：`loss=3.1363`、`gradient_norm=29.1019`、0 更新、只更新 decoder 参数、冻结身体未变化。

## 7. 零更新与训练边界

- 所有 dry-run 均比较参数名/数量与更新前后 state hash，确认 `parameters_unchanged=true`、`parameter_state_unchanged=true`、`optimizer_steps=0`。
- 没有创建 `torch.optim` 对象用于执行更新；没有执行真实 `optimizer.step()`；没有写新 checkpoint；没有改变网络结构、损失权重、特征顺序或监督定义。
- 不读取原始 Blind 数据或封存 holdout；历史训练数据只记录来源与规模，Contact Gate 96/48 特征集单独冻结保存。
- 限制说明（按最小充分验证原则）：Course-2 未重跑 Local/Regression/Decoder 的完整历史训练数据与 541 组正式评估；其 dry-run 使用确定性验证夹具，已验证真实网络、真实损失、反向梯度与零更新结构，但不把夹具分数宣称成历史指标。Contact Gate 则完成了完整 48 组开发集独立复核，并补齐完整训练控制代码（实际参数更新 0 次）。

## Course-7.1 训练真实性与显式数据路径

- Course-6 Decoder 真实微调收据：B/C 各 60 个 optimizer.step、12,391 mapping 参数、初始/最终 mapping SHA 改变、非 mapping 冻结张量未变、B30 SHA-256 `602265554a8b3706bcfa558d09ce02c793ce74d97cf77539fac8eee859edafd9`，完整记录在 `outputs/experiments/course6-decoder-finetune-*`；本轮不重训、不覆盖原始 `decoder_30.pt`。
- 课程训练数据加载支持显式 `--data-root`、`--manifest`、`--evidence-train`、`--evidence-validation`（或 `AZIMUTH_COURSE_DATA_ROOT`、`AZIMUTH_COURSE_TRAIN_MANIFEST`、`AZIMUTH_COURSE_TRAIN_EVIDENCE`、`AZIMUTH_COURSE_VALIDATION_EVIDENCE`），不再以固定时间戳目录作为唯一定位方式；训练复现模式与正式推理模式导入闭包分离。
- 四个模型训练入口完成度：Local/Regression 仅 `inspect/dry-run/evaluate`；Gate 完整循环与需授权的 `--fit`；Decoder Course-6 mapping 微调入口可用但本轮未训练；历史真实训练存在不等于当前版本重新训练。
