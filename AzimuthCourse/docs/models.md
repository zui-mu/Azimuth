## 通用模式使用的自训练 CP2

公共 L5 的20个底姿按姿态五折划分，单折300步，最终20姿300步，AdamW，学习率0.001，权重衰减0.05，种子1701。训练参考投影产生670个可监督偏移和677个有效观测。偏移目标为相对躯干长度的局部坐标差，可靠度软标签为 clip(1/(1+像素误差/9),0.05,1)。损失为有掩码的平滑 L1 加 0.2 倍二元交叉熵。折外按观测等权误差 14.96→13.16 px，原无轮廓相对关节中位误差 51.61→55.43 mm。选权依据是二维误差。

登记名 calibrator_cp2_final.pt，源自 l6-cp2-20261207T145700Z，6307 字节，SHA-256 f2faaac3a673761c54e87e25b813db6217aaa1cc076ff870b77265bd80eaca0b。MLP 26→32→3，共963参数，GELU，Dropout 0.25，推理 eval。每视图每关节独立共享，输入 3×12×26，输出 3×12×3。前两项为 0.2 tanh 限幅的纵横偏移。第三项经 sigmoid，原置信度乘 0.25 + 1.5 sigmoid，裁至 [0.05,1]。无效点仍无效。纵轴朝向双肩中点，右轴为 (-纵轴y,纵轴x)。躯干退化时两项偏移均禁用，侧向证据不足时关闭横向偏移。无观测时除类型外填零，几何未知的字段填零并结合状态位使用，非负残差归一后截到5。

|零基索引|特征|单位或尺度|计算|
|---|---|---|---|
|0|左肩|0 或 1|关节类型独热编码，缺测仍保留类型|
|1|右肩|0 或 1|关节类型独热编码，缺测仍保留类型|
|2|左肘|0 或 1|关节类型独热编码，缺测仍保留类型|
|3|右肘|0 或 1|关节类型独热编码，缺测仍保留类型|
|4|左腕|0 或 1|关节类型独热编码，缺测仍保留类型|
|5|右腕|0 或 1|关节类型独热编码，缺测仍保留类型|
|6|左髋|0 或 1|关节类型独热编码，缺测仍保留类型|
|7|右髋|0 或 1|关节类型独热编码，缺测仍保留类型|
|8|左膝|0 或 1|关节类型独热编码，缺测仍保留类型|
|9|右膝|0 或 1|关节类型独热编码，缺测仍保留类型|
|10|左踝|0 或 1|关节类型独热编码，缺测仍保留类型|
|11|右踝|0 或 1|关节类型独热编码，缺测仍保留类型|
|12|轴向坐标|躯干长|相对髋中点沿肩髋轴投影，截在 ±3|
|13|横向坐标|躯干长|相对髋中点沿正交轴投影，截在 ±3|
|14|纵轴有效|0/1|肩髋齐全且躯干至少20工作像素|
|15|横向符号有效|0/1|双肩与双髋侧向余弦同号且绝对值均≥0.2|
|16|置信度|无量纲|检测置信度裁至 [0,1]|
|17|另两图可预测|0/1|该关节具有留出预测|
|18|预测对退化|0/1|共线或预测几何不可靠|
|19|其余图不足|0/1|少于两路|
|20|留出图残差|50 工作px|预测点到目标观测距离 / 50|
|21|三维不确定性|150 mm|射线传播尺度 / 150|
|22|对极偏差|20 工作px|对极误差 / 20|
|23|CAD 深度差|100 mm|关节深度减对应射线家具深度，除100，截在 ±5|
|24|深度不确定性|150 mm|粗点深度标准差 / 150|
|25|深度线索有效|0/1|有粗点、相机内有效射线、家具交点和不确定性|

本轮公开31例含训练重叠10例、验证重叠2例。纯三图自动选支未采用校准分支。空镜增强18例中12例选择校准分支。原四个自训模型只服务专项。

# 部署身份
A 使用 Local540、Regression900、Gate240、Decoder30 的课程复现文件。B 替换 Regression 为 1200，D300 是独立单候选。原始正式模型与复现 checkpoint 不互换。训练元数据、初始化、配置及验收收据保留在原件与课程登记中。含优化器的文件仅供授权本机使用。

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
- 来源关系：真实训练从冻结足点 1200 步检查点初始化；1200 步训练，开发 guard/rank 自动选择 step 900；`regress900.pt` 用于 Unified v1 初始姿态与接触头上游。Course-8.1 已恢复该初始化流程：`from_lower_checkpoint` 加载 `formal/frozen/unified.pt`（variant=frozen, step=1200, SHA `40b87e...`）并冻结 backbone、深拷贝手部 regressors、新建零权重/[-1,-1,1] bias 的 `states=Linear(174,3)`，不使用已完成训练的 `regress900.pt` 作为初始参数；`from_regression_checkpoint` 只用于恢复/评价/显式微调。
- 训练与推理共享：`training.models.pose_regression.TrainableUpperPose` 继承推理 `UpperPose`，只改变 requires_grad 标记，不复制网络结构、参数名或前向公式。
- Course-8.1 真实训练结果（`docs/course81_regression_training.md`）：24,485 可训练 / 1,154,287 冻结；12 步短跑与 1200 步正式真实更新；四节点 300/600/900/1200 自动选权，600 guard 失败，900 通过并选中（rank `[29,13,35,118,13,10,159,-29.25]`）；历史日志节点、四份开发报告/guard、采样计数、best/last 模型与优化器逐张量一致。新 `best.pt` step900 与正式 `regress900.pt` 张量完全相同，因此 R0/R1 48 例开发集均为 strict 47/48、MPJPE22 11.8913 mm，不代表精度提升；通过 `--regression-checkpoint` 显式加载候选，正式权重未替换。

## 3. Contact Gate

- 结构：`DistanceGate(anchors_m, margins_m)`，6 维输入；`confidence = Linear(4,2)` 作用于 `features[2:] - 0.5`，经 tanh 限制在训练间隔的 4% 内修正两个距离边界；`scale` 2 参数学习温度 `margins*(0.12+0.28*sigmoid(scale))`；输出 rail/thigh/free 三 logits（第三类恒为 0），logits 经温度后取 softmax/argmax。
- 参数量：12（`confidence.weight` 8、`confidence.bias` 2、`scale` 2），缓冲区 `anchors_m`/`margins_m` 各 2（由 `new_train` 活动手计算 anchors 23.845/59.916 mm、margins 12.118/54.779 mm；开发集不参与；不从 `gate_240.pt` 初始化）。
- 训练：短跑 12 步、正式固定 240 步 AdamW，lr 0.03，weight decay 0.03，label smoothing 0.04，seed 91423，增强 generator seed 91434，梯度裁剪 5；active CE + 0.25 inactive CE；训练分布增强（距离/置信度扰动、法向缺失 25%）；CPU 3 torch threads。
- 开发指标：活动手分类 **47/48 = 97.92%**（混淆矩阵 16/0/0，0/16/0，1/0/15），非活动手误激活 0/48；分类标签不是系统级交互成功率。
- 概率质量（未平滑真实标签，开发活动手 48 / 非活动 48）：G0 NLL 0.0916508 / Brier 0.0369788；G12 0.0809796 / 0.0355601；G240 0.0603180 / 0.0294358；非活动手三者相同（概率未被训练改变）。活动手正确概率均值改善，但离散标签与 48 例最终求解结果不变。
- 表达边界：边界偏移严格限于 `margins*0.04`，开发 96 条记录落入扶手/大腿可调区间的数量为 0/96、0/96、同时落入 0/96；给定 `free_logit=0`、logit clamp ±4.5，开发 96/96 记录的可达标签集合为单元素，任何 12 参数排列都不能改变其类别标签。模型实际可学习的是边界微调、条件温度和置信度校准。
- 来源关系：输入几何特征由冻结 `UpperPose` 的 `upper.seed_pose`/SMPL-X 前向、镜像规范与 `GeometryFeatures` 提取；训练/推理共享 `DistanceGate` 与 `support_features`。Course-8.2 通过 `--prepare-data` 仅打开 `new_train/new_validation` 重建 288 条特征，Path A 夹具与历史 `data.json` 逐字段一致、Path B 对历史最大绝对误差 0。G240 与历史 `gate_240.pt` 逐张量一致（max abs diff 0）。
- 候选与推理：新增 `course82_gate_checkpoint_v1`（12 参数/5 状态张量、state_order/features、anchors/margins、optimizer/RNG/augmentation state、data/upstream/config/protocol/model_state SHA、validation_metrics/passed/short_passed）；`--gate-checkpoint` 在 main/pipeline/UnifiedV1/MirrorGateInference 中先严格校验再前向，区分 `legacy_formal`、`course82_formal_accepted_candidate`、`course82_short_diagnostic_candidate`、`course82_initial_diagnostic_candidate`；不合法候选（错误 schema/顺序/特征/shape/NaN/Inf/非正 margin/缺 buffer/身份/上游/步数用途冲突/formal 未达标）全部在推理前拒绝；默认仍加载 `gate_240.pt`。Gate 概率通过 `gate_sides` 实际进入 `unsupported_rail_indices`（p_rail≤0.72、p_free≥0.25、可见间隙≥18 mm）与 `upper_refiner._real_contact_evidence` 的分阶段预算。详见 `docs/course82_gate_training.md`。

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

## 5. Course-7.1 组合确认与训练能力登记

- 严格配对（48 条开发输入，独立评分器、4/1/2 线程、冻结阈值）：A4（原始 A + `stable_v4`）46/48；B4（B30 + `stable_v4`）46/48；A5（原始 A + `obstacle_v5`）47/48；B5（B30 + `obstacle_v5`）47/48。A5 与 B5 在开发集的 `strict/action/feet_correct/hands_both/seat_ok/collision_free/body_clear/左右手通过` 完全一致；A5 平均 MPJPE22 11.8913 vs B5 11.8908 mm（差 +0.0005 mm 以内），平均右腕 10.0437 vs B5 10.0008 mm（+0.0429 mm，均在预注册无实质退化阈值内）。
- 已曝光历史回归揭示 B5 的可复核收益：`blind_plain` B5 35/36、A5 34/36（A5 丢失 `contact_test_high_right_01_thigh_left`，`hands_both` 35 vs B5 36，`forearm_torso` 2 vs B5 1）；`blind_varied` 两者 11/12；历史 AI 仅可用字段、无三维真值。因此最终推荐 **B5（B30 研究 checkpoint + `obstacle_v5`）**，交付显式依赖 B30 候选；A5 保留为仅用原始四份权重取得开发集 47/48 的备选，不作为最终推荐。不自动替换权重。
- 训练真实性登记：四份权重均有历史真实训练来源（见上表）；课程训练入口完成度分别为：`local.pt` 已有 Course-8 真实 Local `--fit`（12 步短跑 + 600 步正式训练、训练常数、恢复、候选加载；新训练 `best.pt` 与正式权重逐张量一致但不自动替换），`regress900.pt` 已有 Course-8.1 真实 Regression `--fit`（12 步短跑 + 1200 步正式训练、冻结协议、开发 guard/自动选权、恢复一致性、历史逐张量复现与 `--regression-checkpoint` 候选加载；新 `best.pt` 与正式权重逐张量一致但不自动替换），`gate_240.pt` 已有 Course-8.2 真实 Gate `--fit`（12 步短跑 + 独立 240 步正式训练、冻结协议、G0/诊断/正式候选区分、恢复一致性、历史逐张量复现与 `--gate-checkpoint` 候选加载；新 G240 与正式权重逐张量一致但不自动替换），`decoder_30.pt` 有 Course-6 mapping 微调真实收据（60 步、12,391 可训练参数、冻结张量未变、B30/B60 SHA 可追溯）。Course-8.1 未训练其他模型，Course-8.2 仅训练 Gate，未执行其他正式权重替换。权重存在或 dry-run 通过不等同于当前版本完成真实训练。

## 6. Course-8 Local 真实训练结果与候选

- 数据：历史 Stage-1 只读显式加载 531 训练/123 验证；训练常数仅由训练集拟合，与历史 `formal/constants.json` 逐字段完全一致（SHA-256 `8cbc94afbb88ba20e4ae319cf011917f3a5a9d095f121993d3780c765d4db300`）。
- 真实更新：短跑 12 步（12 次 `optimizer.step()`，8 个参数张量变化，参数变化范数 1.1594，检查点/优化器/RNG 恢复通过）；正式训练 600 步（600 次更新，8 个参数张量变化，参数变化范数 10.4288），自动验证最小值为 step 540（0.3502218723297119），最终 step 600 为 0.42749813199043274。
- 复现结果：全部 600 步采样索引、训练/子损失、梯度范数、11 个验证点、最佳/最终模型与优化器张量、123 条验证预测与历史精确一致（max abs diff 0）；整文件 SHA 因新增元数据不同，元数据与张量分别登记。
- 候选接入：`--local-checkpoint` 校验 `course8_local_checkpoint_v1` 结构、mode、211/43 维度、34,027 参数、finite、常数身份与 SHA-256；L0（正式 local）与 L1（新训练 `best.pt`）在 48 条开发输入上均为 strict 47/48、collision 48/48，所有逐例布尔/指标与 Local 误差一致。新权重路径为审计输出 `formal/best.pt`（SHA-256 `7550a2ba9fa50cefbdfd1cb1defe9724afab5f8212bd9e3c831fb77d5a677993`），未写回 `research/unified_v1/assets/local.pt`。

## 7. Course-8.1 Regression 真实训练、复现与候选

- 真实训练协议 `protocol_course81.json` 在短跑前冻结（SHA `88a0c4da...`）；真实初始化只接受冻结下肢 `formal/frozen/unified.pt`（variant=frozen, step=1200, SHA `40b87e...`），`regress900.pt` 仅用于历史对照/默认推理。
- 真实结果：短跑 12 次更新；正式 1200 次更新，10 个 trainable 张量变化，参数变化范数 1.1967，冻结 backbone 不变；四节点 300/600/900/1200，600 guard 失败，自动选 step900；best/last SHA `6e40ff7a975086df412571f3c8b0b256bb27ba9f91f695c0fe4b9ec77b42fee5` / `0b240c505e3dc15d7fbfb7777e741dce13e6deec78dffca73dbc996352b86d56`。历史 short 12 步、日志节点、四份开发报告/guard、采样计数、best/last model_state/optimizer 张量全部精确一致（整文件 SHA 因元数据不同，不作判据）。
- 候选校验：`--regression-checkpoint` 要求 `course81_regression_checkpoint_v1`、variant=regress、192 张量 keys/shape/dtype/finite、冻结 backbone 与正式模型一致、输出统计 identity、冻结下肢身份、24,485+1,154,287 参数、model_state SHA 与文件 SHA；默认仍加载 `regress900.pt`。新 best 与正式 `regress900.pt` 张量相同，R0/R1 开发集均 strict 47/48、MPJPE22 11.8913 mm、失败例 index7；负控 short/last 参数不同、实际改变输出、不参与选权。完整细节见 `docs/course81_regression_training.md`。

## 8. Course-8.2 Contact Gate 真实训练与候选结果

- 真实初始化与更新：训练 anchors/margins 仅来自 new_train（23.845/59.916 mm、12.118/54.779 mm），网络 12 个参数零初始化；短跑 12 次、正式 240 次、额外恢复 2 次均执行真实 AdamW/反向/裁剪/`optimizer.step()`；3 个参数张量（12 标量）均发生变化，冻结 buffer 未变。
- 历史复现：短跑权重和正式权重均与历史 short/formal 逐张量一致（max abs diff 0），历史保存的首末损失、梯度范围、anchors/margins、开发混淆矩阵、历史 `predictions_dev.json` 96 只手概率/状态均一致；只比较历史实际存在的字段，未虚构逐步日志。
- 候选接入：`--gate-checkpoint` 支持 `course82_gate_checkpoint_v1`，默认 `gate_240.pt` 的 legacy 格式保持读取兼容；G240 候选正式验收（240 步、backend/gates passed、state order/feature、身份与 SHA、重载一致），G12 短跑与 G0 初始化候选明确标记 diagnostic，非法候选全部在推理前拒绝。CLI 正控实际加载 G240/G0 并记录前向次数 1、logits/概率变化（index12 最大概率差 0.100213）与身份；负控 5 类 CLI 全部失败且未创建输出。
- E0/E1/E2 端到端：E0 封存 R1 证据经身份核对（回归候选与正式 tensor 相同、本地哈希一致、obstacle_v5、48 行、Gate 概率差 0）复用；E1（G240）与 E2（G0）实际执行 48 例，E0/E1/E2 均为 strict 47/48、MPJPE22 11.8913 mm、唯一失败 index7；G0 与 G240 在 41 只活动手概率变化但 0 标签/路由/求解结果变化；Gate 输出概率通过 `gate_sides` 被 `unsupported_rail_indices` 与 `upper_refiner` 阶段预算实际读取。
- 表达限制与错误样例：见 `docs/models.md` §3 与 `docs/course82_gate_training.md`；Gref 与 G240 相同但 G0/G12/G240/Gref 均未在开发集改变分类标签；index19/index40/index7 的具体几何与求解器行为已分阶段记录。详细审计见 `outputs/experiments/course82-gate-training-20261223T142219Z/`。

## Decoder 的三个权重来源

正式 decoder_30.pt 继续默认启用。Course-6 B/C 属于从正式权重开始的微调。Course-8.3 从 SDF-150 续训，使用独立的 `course83_decoder_candidate_v1`。部署时显式提供 `--decoder-checkpoint`，同目录保留 acceptance.json，将独立核对过的验收摘要传入 AZIMUTH_DECODER_RECEIPT_SHA256。路径、参数或收据不匹配均报错。未选中、初始、临时及历史协议末步仅允许加 `--allow-diagnostic-checkpoint` 作诊断。训练状态不能直接充当推理候选。

共享映射从每侧 48 维特征给出 7 维原始量，位置、轴角和肘摆在 tanh 后分别按 0.17 m、1.2 rad、π/4 缩放。活动肩肘腕经 IK、扶手或腿面保护后更新。运行记录保留映射输出、腕目标、旋转、摆角、关节位置与实际权重摘要。

## 四模型清单 v1

|角色|输入与输出|初始化和正式阶段|选权|
|---|---|---|---|
|local|211 维局部特征到 43 维掌足、法向及根高修正|seed 37，末层零初始化，600 步|验证损失最小，540|
|regression|RGB、相机、家具与纠正观测到姿态和平移|冻结下肢 1200 步初始化，仅更新上身，1200 步|通过保护后排序，900|
|gate|每侧 6 个距离特征到扶手、大腿和自由三类概率|训练侧锚与间隔，网络零初始化，240 步|正式验收 G240|
|decoder|每侧 48 维到 7 维腕目标、旋转和肘摆|SDF-150 后 forward-rail 续训 240 步|通过开发门槛并独立重载，30|

生成清单时登记 schema_version=1、非空 bundle_id、kind=reproduction、models。models 恰含上表的四个键。每行字段如下，文件路径以项目资产根为基准，摘要通过独立审阅的交接数据取得。示意单行如下。

```json
{"role":"decoder","model_id":"unified.decoder_30","checkpoint_type":"course83_decoder_candidate_v1","path":"outputs/experiments/RUN/checkpoints/decoder_30.pt","training_source":"RUN","sha256":"<file digest>","step":30,"config_sha256":"<training config digest>","diagnostic":false,"acceptance_sha256":"<external review digest>"}
```

其余三行分别使用 unified.local / course8_local_checkpoint_v1、unified.regress900 / course81_regression_checkpoint_v1、unified.gate_240 / course82_gate_checkpoint_v1，省略 acceptance_sha256。training_source 为相对路径中的实验目录名。Decoder 同目录保留 acceptance.json，指定独立摘要。由保管者在核实四个来源与选择后封存整个清单摘要。任一身份不符会拒绝运行。课程默认与正式 expanded 未变。
