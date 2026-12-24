# 交付边界
运行不需要训练数据。复现需要另行准备原数据、初始化文件和独立授权。源码包不含训练状态、独立集或其真值。下文为历史训练记录。

# 课程训练源码使用与验证说明

> [Course-8.2.1 更新授权与候选用途](course821_release.md) 已生效。下文旧训练命令仅保留历史复现信息，实验权重不随 Git 发布。G0/G12 推理须额外指定 --allow-diagnostic-checkpoint。

Course-2 的目标是把原研究项目已有的神经网络成果整理为课程项目中能阅读、配置、运行和复核的独立训练体系。`--inspect`、`--dry-run`、`--evaluate` 均不执行真实优化器更新；**不更新参数、不覆盖 checkpoint、不生成新 checkpoint**。Contact Gate 已在 Course-8.2 完成真实 `--fit` 训练（12 步短跑 + 独立 240 步正式 + 2 步恢复一致性核对）；dry-run 仍保持 0 真实更新。

## 0. Course-2.1 配置与完整训练控制

- **Contact Gate**：`training/config.py` 读取 `configs/training/contact_gate.yaml`，实际消费 features/order、seed、short_steps=12、train_steps=240、lr=0.03、wd=0.03、label_smoothing=0.04、inactive_weight=0.25、grad clip=5、augmentation 与 gates（每类至少 15/16、非活动误激活上限 0/48）；checkpoint_schema、CPU 3 线程、固定 240 步无步间选择策略也由配置校验。真实训练只允许经 `run_gate_fit()` 执行。旧 `fit_real_training()` 及 `training_loop(intercept_only=False)` 均拒绝更新。`--dry-run` 使用 `InterceptingOptimizer` 走完 240 步控制流但不修改参数并做内存序列化/恢复与四份 checkpoint 哈希核对。`--fit` 需要显式 `AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1`，强制 `--data-json`、新 `--out-dir` 与冻结 `--protocol`；另支持 `--prepare-data`、`--freeze-protocol`、`--write-g0`。输出 `config.meta`、`consumed_fields`、`metadata_only_fields`。
- **Local / Regression / Decoder**：同样读取各自 YAML；实际消费 seed、gradient_clip（Local 还消费 loss_terms，Decoder 消费 loss_weights、checkpoint_step、training_clearance_margin_m、second_palm_ceiling_mm）；其余如 steps/lr/selection 等为 `metadata_only_fields`，不会伪装成已执行训练预算。未知字段被拒绝。
- 训练配置不改变推理模型结构、权重或阈值；不调用 Blind/holdout；配置读取与 dry-run 不进行真实参数更新，授权 `--fit` 的更新边界见本页各模型与 Course-8.2 章节。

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
- AdamW / short_steps=12 / train_steps=240 / lr 0.03 / wd 0.03 / label_smoothing 0.04 / seed 91423 / augmentation seed 91434 / grad clip 5 / CPU 3 torch threads（interop=1）
- `L = L_active + 0.25 * L_inactive`
- 训练 8 家族 / 96 组（72 个唯一数值姿态；192 逐手行；活动手 rail 32 / thigh 32 / free 32；非活动 96）；开发 4 家族 / 48 组（36 个唯一姿态；96 逐手行；活动手每类 16；非活动 48）；非活动手训练/开发误激活要求 0
- 数据：`training/datasets/contact_gate_data.json` 为已登记 Path A 夹具；Path B 可由 `--prepare-data` 仅打开 `new_train/new_validation` 重新构建 288 条逐手特征（底层 `load_new_split`/`load_evidence` + 共享推理 GeometryFeatures，不使用 `upper.final_pose`、参考姿态或历史 Gate 输出概率；两路径分开验收）。课程 8.2 Path A 夹具与历史 `data.json` 逐字段一致，Path B 对历史最大绝对误差 0。
- 模型：推理 `DistanceGate` 与 `support_features` 被 `training.models.contact_gate` 原样重导出；12 个可训练参数（confidence.weight [2,4]、confidence.bias [2]、scale [2]），冻结 anchors_m/margins_m（由 new_train 活动手正负例距离计算，不用开发集）。
- 候选 checkpoint：`course82_gate_checkpoint_v1` 包含 model_version/model_state/steps/seed/state_order/features/anchors/margins/optimizer_state/RNG/augmentation state/data_identity/upstream_identity/config_sha256/protocol_sha256/model_state_sha256/validation_metrics/passed/short_passed；正式候选固定 240 步 + 门槛通过，诊断候选（G0/短跑）显式标记且不放宽正常验收。推理侧 `--gate-checkpoint` 先校验再前向，默认仍为正式 `gate_240.pt`。
- Course-8.2 真实结果：短跑 12 次真实更新、独立正式 240 次更新、额外 2 步恢复（step13 损失/梯度与 step14 模型/优化器均与正式对应步一致）；G240 与历史 `gate_240.pt` 逐张量一致；开发活动手 47/48、非活动 0/48，NLL/Brier 改善（G0 0.09165/0.03698 → G240 0.06032/0.02944）；开发 96/96 记录的可达标签集合为单元素，分类标签未变化。失败尝试（短跑后收尾统计 bug、无 checkpoint）与 266 次总真实步数的超限说明见审计目录 `outputs/experiments/course82-gate-training-20261223T142219Z/known_issues.md`。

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

- 共享网络：`TrainableUpperPose` 继承推理 `UpperPose`；`from_lower_checkpoint` 使用冻结下肢 `formal/frozen/unified.pt`（variant=frozen, step=1200）真实初始化（backbone 冻结完整加载、深拷贝左右手 regressors、states Linear(174,3) 零权重 + bias=[-1,-1,1]）；`from_regression_checkpoint` 只用于恢复/评价/显式微调，拒绝将 `regress900.pt` 当作初始化或混用类型。仅 `regressors.*`、`states.*` 可训练（24,485），`backbone.*` 冻结（1,154,287）。
- 提取损失：`training/losses/pose_regression_loss.py` 保留原始 `upper_loss` 公式及辅助函数（`modify_rgb`、`perturb_evidence`、`reconstruct_joints`、`project_joints`、`_palm_geometry`、`_rail_geometry`、`_match` 等）。
- 表面接触损失：`training/losses/upper_surface_training.py` 保留历史 `UpperSurfaceContact.loss` 的全部手/前臂/掌/大腿区域惩罚与权重。
- 数据/采样：`training/datasets/pose_regression_dataset.py` 只加载允许的 old_train 531 + new_train 96 训练行与 old_validation 123 + new_validation 48 开发行；显式 `--data-root/--manifest/--stage1-root/--evidence-root/--initializer`，严格按历史 `Sampler`（2 旧 : 1 新、类别循环有放回、新数据手/脚配对与 2 个 varied 槽）和 `modify_rgb`/`perturb_evidence` 运行。参考姿态/网格/标签只进入监督或独立评分。
- 开发评价/选权：`training/evaluation/regression_dev.py` 独立复现 `hand_counts/dev_score/score_dev/guard`（old_validation 123 + new_validation 48，24 对配对，lower/hand guard 阈值与历史一致；rank 采用手部 exact 总数、new strict_joint、body_clear、lower rank 余项）；仅 guard 通过检查点参与选权，无合格时返回 `NO_ELIGIBLE_CHECKPOINT`。
- `--dry-run` 使用 `fresh_rest` 真实 RGB 与 `armchair_high` CAD 构造固定 batch（参考姿态取共享网络初始前向的固定值，像素/可见性为零占位），执行真实 `upper_loss` 前向、反向和梯度裁剪；结果：`loss=6.2419`、`gradient_norm=2.1207`、可训练参数 24,485、冻结参数 1,154,287、冻结参数无梯度、0 更新。

## 6. Target Decoder

- 共享网络：`training.models.target_decoder` 重导出推理 `ForwardRailTargets`、`RailBoxSDF`、`MirrorGateInference`、`configure_rail_mesh`；`decoder_30.pt` step 30 以 `strict=True` 加载，非手臂 49 关节与 `regress900` 主干冻结。
- 提取损失：`training/losses/target_decoder_loss.py` 保留 `training_loss` 与 15 项权重（腕/肘/掌接触/表面/整手净空/SDF 缓冲与内部穿透/第二掌区上限/前向避让阀值等）；`wrist_objectives.py`、`rail_objectives.py`、`forward_objectives.py` 保留 `palm_fit`、`rail_palm_ceiling`、`rail_sdf_terms`、`valve_penalty`。
- `--dry-run` 在 `armchair_high` 单批固定扶手态上执行真实共享 decoder + 真实 15 项训练损失前向/反向；结果：`loss=3.1363`、`gradient_norm=29.1019`、0 更新、只更新 decoder 参数、冻结身体未变化。

## 7. 零更新与训练边界

- 所有 dry-run 均比较参数名/数量与更新前后 state hash，确认 `parameters_unchanged=true`、`parameter_state_unchanged=true`、`optimizer_steps=0`。
- dry-run 不创建可用于更新的真实 `torch.optim` 对象，不执行 `optimizer.step()`，不写新 checkpoint；Course-8.2 的 Contact Gate 真实训练仅在显式授权下运行，不改变网络结构、特征顺序、损失权重、门槛或正式默认推理。
- 不读取原始 Blind 数据或封存 holdout；历史训练数据只记录来源与规模，Contact Gate 96/48 特征集单独冻结保存。
- 限制说明（按最小充分验证原则）：Course-2 未重跑 Local/Regression/Decoder 的完整历史训练数据与 541 组正式评估；其 dry-run 使用确定性验证夹具，已验证真实网络、真实损失、反向梯度与零更新结构，但不把夹具分数宣称成历史指标。Contact Gate 则完成了完整 48 组开发集独立复核与训练控制代码；Course-8.2 进一步完成真实 12+240+2 次更新与候选接入，详见下文与审计目录。

## Course-7.1 训练真实性与显式数据路径

- Course-6 Decoder 真实微调收据：B/C 各 60 个 optimizer.step、12,391 mapping 参数、初始/最终 mapping SHA 改变、非 mapping 冻结张量未变、B30 SHA-256 `602265554a8b3706bcfa558d09ce02c793ce74d97cf77539fac8eee859edafd9`，完整记录在 `outputs/experiments/course6-decoder-finetune-*`；本轮不重训、不覆盖原始 `decoder_30.pt`。
- 课程训练数据加载支持显式 `--data-root`、`--manifest`、`--evidence-train`、`--evidence-validation`（或 `AZIMUTH_COURSE_DATA_ROOT`、`AZIMUTH_COURSE_TRAIN_MANIFEST`、`AZIMUTH_COURSE_TRAIN_EVIDENCE`、`AZIMUTH_COURSE_VALIDATION_EVIDENCE`），不再以固定时间戳目录作为唯一定位方式；训练复现模式与正式推理模式导入闭包分离。
- 四个模型训练入口完成度：Local 已有 Course-8 真实 `--fit`（12 步短跑 + 600 步正式训练，历史逐张量等价）及常数拟合/恢复/候选加载；Regression 已有 Course-8.1 真实 `--fit`（12 步短跑 + 1200 步正式训练、冻结协议、开发 guard/选权、恢复一致性、历史逐张量复现与 `--regression-checkpoint` 候选加载）；Gate 已有 Course-8.2 真实 `--fit`（12 步短跑 + 独立 240 步正式训练、冻结协议、G0/诊断/正式候选区分、恢复一致性、历史逐张量复现与 `--gate-checkpoint` 候选加载）；Decoder Course-6 mapping 微调入口可用；历史真实训练存在不等于当前版本重新训练。

## Course-8 Local 真实训练与复现

Local 训练入口现支持 `--fit-constants`、`--fit`、`--train`/`--validation`/`--data-root`、`--constants`、`--out-dir`、`--resume`、`--checkpoint`、`--steps`、`--validate-every`、`--threads`；真实训练必须设置 `AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1`，默认关闭。历史 stage1.py 仅用于只读复现核对，课程代码不导入或调用它。

数据仅从显式训练集拟合常数（与历史 `formal/constants.json` 逐字段一致，SHA-256 `8cbc94...`）；采样按 seed 37 重建 16+物理对+手对，记录每步索引；600 步正式训练真实更新 600 次、最佳验证损失 0.3502218723 自动选中 step 540，最终 step 600 为 0.4274981320；与历史结果的 600 步损失/子损失/梯度、11 个验证点、最佳/最终模型与优化器张量、验证预测全部精确一致。L0/L1 开发集 48 例均为 47/48 且预测/本地误差一致。完整训练、图表与口径见 `docs/course8_local_training.md`。

## Course-8.1 Regression 真实训练与复现

- 真实入口支持 `--fit`、`--data-root/--manifest/--stage1-root/--evidence-root/--initializer/--config/--out-dir/--steps/--resume/--checkpoint/--threads/--protocol/--smplx/--palm-regions`；必须显式设置 `AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1`，默认关闭。
- 初始化只接受冻结下肢 `formal/frozen/unified.pt`（variant=frozen, step=1200, SHA `40b87e...`），正式 `regress900.pt` 仅用于历史对照与默认推理。参数 24,485 可训练（regressors+states）/1,154,287 冻结 backbone；states 权重零初始化、bias=[-1,-1,1]。
- 冻结协议 `protocol_course81.json` 在短跑前写入（SHA `88a0c4...`）；仅加载允许四 split，训练 627 行（409 唯一数值姿态、415 anchor、74 family、9 家具资产）；采样 800 旧/400 新 batch，6400/3200 抽取（总 9600），与历史 formal receipt 及独立重建逐 step 一致；损失/增强/扰动/优化器保持历史语义。
- 真实结果：短跑 12 次更新（10 参数张量变化，与历史 short 12 步损失/梯度/子损失逐字段一致）；正式 1200 次更新（10 张量变化，参数变化范数 1.1967，四节点 300/600/900/1200；600 guard 失败，900 自动选中，rank [29,13,35,...]，best/last SHA `6e40ff7a...`/`0b240c50...`）；历史日志节点、四节点 development/guard、history、采样计数、best/last model_state+optimizer state 全部精确一致；两额外恢复步 13–14 与正式对应步完全一致且不计入 1200。
- 候选入口 `--regression-checkpoint` 校验 schema/variant/model_state/冻结 backbone/输出统计/初始下肢身份/24,485+1,154,287 参数/model_state SHA/文件 SHA；默认仍 `regress900.pt`。新 best 与正式 `regress900.pt` 逐张量相同，R0/R1 48 例均为 strict 47/48、MPJPE22 11.8913 mm、唯一失败 index7；负控 short/last 真实改变输出且不参与选权。新增 `tests/test_course81_regression_training.py`；未替换任何正式权重，未提交/推送，停止在 Course-8.1。详见 `docs/course81_regression_training.md`。

## Course-8.2 Gate 真实训练、贡献分析与候选接入

- 新增 `--prepare-data`（仅允许 `new_train/new_validation`，复用底层 `load_new_split`/`load_evidence`；不调用 Regression 全四 split 加载；缓存处于 Local 之后的冻结证据阶段；使用 `upper.seed_pose`，不读历史 Gate 概率）、`--freeze-protocol`（在任何真实 `optimizer.step()` 前写入 FROZEN 协议并登记独立 SHA-256）、`--write-g0`、真实 `--fit`（`--data-json/--out-dir/--protocol/--steps`）、`--resume --checkpoint`。未授权拒绝授出；缺少输出目录/协议/数据路径拒绝；课程 8.2.1 仅允许通过授权账本进入真实更新。
- 修复的既有缺口：`short_steps`/`gates` 现在参与短跑/正式调度和验收；`validate()` 检查 UID/左右手唯一配对/活动+非活动各一/相机三元组/有限特征与范围/家族隔离；输入特征前后方向、手掌侧别与活动标签由真实数据绑定；`MirrorGateInference` 不再固定读取 `gate_240.pt`，支持校验后的 `--gate-checkpoint` 并拒绝错误 schema/顺序/特征/shape/NaN/Inf/非正 margin/缺 buffer/身份/上游/步数用途冲突；Gate 概率通过 `gate_sides` 实际进入 `unsupported_rail_indices` 与 `upper_refiner._real_contact_evidence`，并非只写收据。
- 真实结果：短跑 12 步（3 张量/12 参数变化，与历史 short 张量及首末损失/梯度一致）、正式 240 步（与历史 formal/official `gate_240.pt` 逐张量一致）、2 步恢复（step13 损失/梯度、step14 模型/优化器与正式一致）；G0/G12/G240/Gref 开发活动手均 47/48、非活动 0/48；活动手 NLL G0 0.0916508 → G12 0.0809796 → G240 0.0603180，Brier 0.0369788 → 0.0355601 → 0.0294358；非活动概率不变。
- 表达边界与最终系统：anchors 23.845/59.916 mm，margins 12.118/54.779 mm，边界可调 ±4%（23.360–24.329 / 57.725–62.107 mm），温度范围 margins×[0.12,0.40)；开发集落入任一可调区间的记录 0/96，解析可达标签集合均为单元素（96/96 固定），256 组极端参数采样无违例。E0（封存 R1）/E1（G240）/E2（G0）48 例最终指标与路由完全相同：strict 47/48、MPJPE22 11.8913 mm；G0→G240 41 只活动手概率改变但标签改变 0，说明当前开发集上概率改善未改变求解行为。
- 错误案例：index19 真实 rail，p_rail 0.580、第二近扶手距离 22.79 mm、掌区最小间隙 15.25 mm 不满足 abstention 全≥18 mm，v1 保持 rail 且 strict true；index40 真实 hover 但 p_rail 0.612/p_free 0.384 被判 rail（第二近 22.55 mm，同姿 plain 外观 index13 则判 free），初始 route [2,0]，几何求解器因弱阳性+可见手掌间隙均≥18 mm 触发 lower+rail_abstention，applied route [2,2]，strict 由 false 变 true、right_hand_pass 由 false 变 true、MPJPE55 16.416→10.912 mm；index7 Gate 判 thigh 正确（p_thigh 0.981），但 feet_correct/action 失败的最终下肢问题与 Gate 无直接关系。
- 文档与测试：新增 `tests/test_course82_gate_training.py`（配置消费、校验负控、授权、候选契约/负控/前向消费、损失项）；全课程测试 124 通过、`main.py --verify-only`、`verify_specs.py`、`git diff --check` 通过。未替换正式权重、未改变默认 `expanded`/legacy、未提交/推送/合并；停止在 Course-8.2。完整表格、协议、失败尝试与范围见 `docs/course82_gate_training.md` 与审计目录。

## Course-8.3 历史 forward-rail 续训

在课程根目录设置 PYTHONPATH 包含 src、当前目录与本地依赖。使用 Python 3.12。运行 `python -B -m training.train_decoder --forward-rail PHASE --protocol FILE`，原 Course-6 命令保持有效。每轮先在新的项目实验目录绑定新协议、授权、数据、保护基线与源码摘要。不要用历史授权重跑。完整的本机准备命令和参数记录在该次实验 run.md。

1. prepare 校验已冻结缓存，diagnose 做零更新前后向、状态重载与梯度诊断。验证技术测试和首步一致后签收 preflight.json。
2. 经新授权设置 AZIMUTH_COURSE_RUN_ID、AZIMUTH_COURSE_PROTOCOL_SHA256 和 AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1。依次用 short、formal、recovery 跑 12、240、2 步，统一 SQLite 预占与确认，失败也计入，禁止重置。正式训练从 SDF-150 重新开始。恢复仅用正式 step12。
3. 撤销授权环境变量后用 evaluate，独立重载并发布带验收收据的实验候选。开发 48 条只按门槛通过者的联合、扶手、大腿、负碰撞及身体净空字典序选权，平局取早，无合格则退出选权。123 条旧记录只提供下肢保护。最终评价分开报告已知类别、真实 Gate 直接预测和 obstacle_v5 配对结果。

## Course-8.3.1 独立零更新入口

课程目录按 README 设置 Python 与资产路径。以下变量均由数据保管者提供，输出使用全新路径。旧 531/123 与新增 96/48 分别按已登记训练和开发划分，禁止引入盲测。Local 从旧训练行生成常量，Regression 组合 627/171 条，Gate 在新数据生成 192/96 条左右侧特征。可另用三个模块的 --dry-run 和 --evaluate --checkpoint 运行技术检查，Local 与 Regression 的 evaluate 是夹具和单例检查，完整开发结果用 joint 评价。

```powershell
python -B -m training.prepare_supervision local --stage1-root $stage --output $localDraft
python -B -m training.train_local --fit-constants --train "$stage/data/train" --data-root $root --out-dir $constants
python -B -m training.prepare_supervision regression --stage1-root $stage --manifest $manifest --initializer $lower1200 --evidence-root $contactRun --output $regDraft
python -B -m training.train_classifier --prepare-data --data-root $root --manifest $manifest --evidence-root $contactRun --out-dir $gateData
python -B -m training.train_decoder --forward-rail draft --rail-inputs $inputs --protocol $draft
python -B -m training.train_decoder --forward-rail prepare --protocol $draft
python -B -m training.train_decoder --forward-rail diagnose --protocol $draft
python -B -m training.train_decoder --forward-rail score-existing --protocol $draft --rail-candidate $selected
python -B -m unittest discover -s tests -v *> "$run/course_tests.log"
python -B -m training.train_decoder --forward-rail attest --protocol $draft
```

$draft 指向 outputs/experiments 下新实验的 draft.json，$run 为其父目录。$inputs 为 JSON 字典，每键对应 {"path":"项目内相对路径","sha256":"外部核定值"}。必需键为 init、manifest、scope、new_train、new_validation、lower、previous_protocol、reference_probe、smplx_neutral、unified.local、unified.regress900、unified.gate_240、unified.decoder_30、unified.config、unified.palm_regions。scope 提供两组 UID 顺序及缓存哈希，lower 提供已封存的 contract、baseline、teacher、maximum、short，reference_probe 为原始首批损失与梯度记录。开发观测清单是按开发顺序排列的 48 个 path 和 sha256 对象，指向含 meta、observations 和 visual_context 的原始缓存。开发参考取准备后的 scoped.pt。

以上操作均无更新。将来若获单独授权，在全新实验的 draft 与 prepare 后、diagnose 前运行 --forward-rail freeze。只能使用外部新提供的 authorization.json 和已批准的预算。用生成的 frozen.json 替代草案并由外部固定协议摘要，再执行诊断和测试并 attest。独立保管者复查后设置 AZIMUTH_DECODER_PREFLIGHT_SHA256。校验同时绑定实际源码、配置、输入、缓存、初始化、首批梯度、测试日志和授权。草案预检不可转用。末步默认仅诊断，只有 draft 显式 --allow-last 且冻结、过全门槛、胜出并重载通过才可用于普通候选。历史选择不变。

四项正式训练阶段合计 2280 步。另计每项短跑 12 步和恢复 2 步。Course-8.2 首次失败另耗 12 步，实际 266/254 超限。前置下肢训练、SDF 阶段、Course-6 微调均不计入 2280。已知正确接触的 Decoder strict 36/48，真实 Gate 直接预测 35/48，几何精修后 47/48。活动手分类准确率与完整姿态 strict 分开计算。精修可能掩盖直接预测差异，须同时检查两阶段。缓存观测耗时不含检测，原图 CLI 另计。
