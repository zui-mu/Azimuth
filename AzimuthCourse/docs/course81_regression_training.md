# Course-8.1：Regression 上肢姿态回归真实训练、历史复现与候选接入

> 这里记录原实验，新的真实更新必须遵循 [Course-8.2.1 统一预算](course821_release.md)。


## 1. 范围与保护边界

本轮只训练 Regression 的 `regress` 分支（`TrainableUpperPose`）；不训练历史 `ik` 分支，不训练 Gate/Decoder/Local/YOLOX/DWPose/几何求解器，不修改课程默认 `legacy`、主项目 `expanded` 或四份正式权重。所有真实训练、缓存、检查点、图表与审计输出均位于新的审计目录 `outputs/experiments/course81-regression-training-20261223T122159Z/`。模型权重未写回 `research/unified_v1/assets/`，未提交、未推送、未进入 Course-8.2。

## 2. 模型初始化与网络契约

- 共享推理网络：`src/azimuth/prediction/unified/_core/upper_model.py` 的 `UpperPose`。训练类 `training.models.pose_regression.TrainableUpperPose` 继承它，仅改变参数更新范围。
- **真实初始化**必须使用 `TrainableUpperPose.from_lower_checkpoint(...)`：输入冻结下肢 `formal/frozen/unified.pt`（`variant=frozen`, `step=1200`, SHA-256 `40b87e7bbc8b0fb15aa4d77c9134ae25cdbcf36ab1d4a77e2bb2fe16b0bee9b2`），加载并冻结完整 `StabilityPose` backbone；深拷贝左右手 `part_residual` 回归头为可训练 `regressors`；创建 `states = Linear(174,3)`，权重零初始化、bias 为 `[-1,-1,1]`；不创建 `ik` 分支。
- **正式模型** `regress900.pt`（SHA `b016cdfe...`）只用于历史对照和默认推理，禁止作为本轮真实初始可训练参数。`TrainableUpperPose.from_regression_checkpoint(...)` 仅用于恢复、评价或显式微调；两类检查点由 variant/step/state keys 明确区分并拒绝混用。
- 参数量：可训练 `regressors.*` + `states.*` **24,485**；冻结 backbone **1,154,287**；总计 **1,178,772**。训练结束十个可训练参数张量全部发生变化，冻结参数无梯度且训练前后逐张量不变。
- 回归头：每侧 `Linear(174,64) → SiLU → Linear(64,12)`，分别改正手臂关节 `left=(13,16,18,20)`（left collar/shoulder/elbow/wrist）与 `right=(14,17,19,21)`；46 个其余 SMPL-X 关节、手指、面部和根平移保持冻结/由 backbone 派生。
- 前向数学（与历史一致）：backbone 输出 `seed_pose`、`translation` 与左右手上下文；每侧
  `difference = (regressor(context) - baseline) * target_scale`；
  `pose[:, ARM] = seed_pose + 0.65 * tanh(difference / 0.65)`；
  `states(context)` 输出 rail/thigh/free logits。Regression 内部 `states` 头与后续独立 `gate_240.pt` 分开，不混用。
- 输入：三视角 `uint8 [B,3,3,120,160]` RGB（`/127.5-1`）、`float32 [B,3,16]` 标定/家具相机编码、家具 collision boxes/mask/supports、冻结视觉几何证据；输出为 69 维 packed 参数（前 22 关节原生轴角弧度 + 原生根平移米）。参考姿态、参考关节、参考表面和接触标签只进入监督损失和独立评分。

## 3. 真实数据与分集

数据通过显式 `--data-root --manifest --stage1-root --evidence-root --initializer --config --out-dir --steps --threads --protocol` 传入，不使用固定时间戳目录或读取禁止分集。仅加载 `old_train`、`new_train`、`old_validation`、`new_validation` 四个允许分集；不读取 `old_internal`、`old_archive`、`old_armchair`、`new_test`、`blind`、`historical_ai` 或封存私有数据。

- 训练记录：旧训练 **531** + 新增训练 **96** = **627** 条；开发记录：旧验证 **123** + 新验证 **48** = **171** 条。
- 627 条训练记录实际分布：439 个唯一 ID、**409 个唯一数值姿态**、415 个 pose_anchor、74 个 family、9 个家具资产；类别 armchair 251 / bed 80 / bench 80 / hard_chair 216。旧训练 337 唯一姿态、66 family、7 家具；新训练 72 唯一姿态、8 family、2 家具。相同数值姿态多行组 218 组（额外 218 行），其中同姿态不同外观 212 组；每条记录 3 视图，共 1881 个 view 记录（627 个 view 目录）。
- 接触语义：旧训练手状态无标注（531 null）；新训练 rail/thigh/hover 各 32；抬脚状态 null 323 / left 156 / right 148；旧训练 rail_contact `(F,F)/(F,T)/(T,F)=494/33/4`、thigh_contact `(F,F)/(T,F)/(T,T)=396/105/30`；新训练 rail 与 thigh 分布均为 `(F,F)/(F,T)/(T,F)=64/16/16`。标注有效性/证据覆盖率（valid/total）：旧训练 foot 2124/2124、hand 4248/4248、palm_normal 1061/1062（1 缺测）、pelvis 531/531；新训练 384/384、768/768、191/192、96/96；旧验证 492/492、984/984、246/246、123/123；新验证 192/192、384/384、95/96、48/48。
- 训练/验证按 family、数值姿态哈希、pose_anchor、RGB 哈希、view anchor、uid 检查，所有交集均为空；验证集不拟合常量、不进入梯度或采样，只用于开发 guard/rank 选权。
- 证据只从显式冻结证据缓存读取四个允许分集（`old_train.pt`、`old_validation.pt`、`new_train.pt`、`new_validation.pt`），不使用封存或其他分集。

## 4. 采样、增强与损失

- 采样复现 `run_contact.Sampler` / `schedule.choose_indices` / `difference_pairs`：每 3 个 batch 前两个来自旧训练、第三个来自新训练（`step % 3 == 0` 为新）；旧数据按类别循环（armchair/bed/bench/hard_chair）在资产桶中有放回抽取，batch 8 有放回抽行；新数据按家具分组、手/脚差异配对（3 对，手/脚交替）并加入最多 2 个 varied 槽位再补足。1200 步预期与实际均为 **800 旧 batch / 6400 抽取 + 400 新 batch / 3200 抽取 = 9600**；类别计数与历史 receipt 完全一致（old/armchair 1600、bed 1600、bench 1600、hard_chair 1600、new/armchair 3200）。独立重建对照 1200 步逐资产/索引/配对完全一致，见 `sampling_comparison.csv`。
- 图像增强沿用 `modify_rgb`：每个 batch/view 通道 gain `U[0.85,1.15]`、offset `U[-0.10,0.10]` 并 clamp `[-1,1]`，`torch.Generator` seed `91434`；不加入新增强。
- 视觉证据扰动沿用 `perturb_evidence`：四组点 dropout 0.15、jitter 半径 `[0.002,0.004]` m、掌/腕向下 spike 概率 0.075（幅度 `-0.005-0.003*depth` m），不修改监督标签；generator seed `91446`。
- 损失复用 `training.losses.pose_regression_loss.upper_loss` 与 `upper_surface_training.UpperSurfaceContact`，权重与历史相等：pose 0.20、joints 0.70、wrists 0.42、palm 0.45、palm_normal 0.11、projection 0.30、rail_positive 0.28、rail_negative 0.20、hand_state 0.12、pair_hand 0.15、surface 0.25、ik_regularization 0.015。regress 无 IK 模块，`ik_regularization` 保持历史零语义；固定手部监督顶点左 780、右 778。
- 优化器：AdamW，`lr=0.00015`、`weight_decay=0.001`、clip 5.0、CPU 4 threads、seed 91423、Python `Random(91423)`、torch gen `91434/91446`；batch 8。真实更新顺序：`zero_grad(set_to_none=True) -> forward -> upper_loss -> backward -> clip_grad_norm_ -> optimizer.step()`。

## 5. 真实训练结果

- 协议 `protocol_course81.json` 在短跑前冻结（status FROZEN，SHA-256 `88a0c4da588b1022c5fe9e984ac1f8e919d3370509137dddfa02f532978f59ad`）；训练前预检失败只发生两次（协议字段读取路径、重复设置 interop threads），均未执行真实 Regression 更新，修正后重新冻结并保留失败预检文件于 `work/`。
- 12 步短跑：实际执行 **12 次 optimizer.step()**，10 个可训练参数张量变化，参数变化范数 0.0844，检查点/优化器/RNG 重载与冻结/参数/不变性检查全部通过；12 步总损失、梯度范数、分组梯度与全部子损失逐字段与历史 short receipt 完全一致。
- 独立正式 1200 步：重新用冻结下肢初始化（初始状态 SHA-256 `c142a754...`），实际执行 **1200 次 optimizer.step()**，总损失有限，10 张量变化，参数变化范数 1.1967，冻结不变。节点 300/600/900/1200 分别保存 `checkpoints/step_*.pt`、`development_*.json`、`guard_*.json`、`selection_step_*.json` 与 `best.pt/last.pt`。
- 自动 guard/rank：300 通过（rank `[26,13,32,118,13,10,159,-29.33]`，选中）；600 `rail/thigh` guard 失败（rank `[21,13,34,...]`，不选）；900 通过（rank `[29,13,35,118,13,10,159,-29.25]`，选中）；1200 通过（rank `[28,14,34,...]`，低于 900，不选）。最终自动选择 **step 900**（无硬编码），best SHA `6e40ff7a975086df412571f3c8b0b256bb27ba9f91f695c0fe4b9ec77b42fee5`，last（step1200）SHA `0b240c505e3dc15d7fbfb7777e741dce13e6deec78dffca73dbc996352b86d56`。若所有 checkpoint 不合格会返回 `NO_ELIGIBLE_CHECKPOINT`，不强行选择最后一步。
- 两额外恢复验证：从 short step12 的 `last.pt` 在独立 `recovery/` 目录恢复并执行 step13–14 共 2 次额外更新，与正式 1200 步对应两步的损失、子损失、梯度、采样和配对逐字段完全一致；该两额外步不计入正式 1200 步，且其 step14 guard 不合格时如实记为 `NO_ELIGIBLE_CHECKPOINT`。

## 6. 历史复现与首次差异

`historical_reproduction.json`：short 12 步全部逐字段一致；正式所有日志节点（1/50/100/.../1200）损失一致，四份 guard/development 报告逐字段一致，历史 history 一致，采样计数一致，best/last 的 model_state 与 optimizer state 张量、param_groups、samples 全部一致。整文件 SHA 因新增 schema/源代码/数据身份/RNG/采样器元数据不同；权威比较是张量、采样索引/配对、损失/子损失、梯度范数、开发报告和预测。没有数值差异，`first_observed_difference=null`。历史日志只有有限节点，不声称对未保存的 1200 步逐 step 数据做比较。

## 7. 候选消费与端到端结果

- `--regression-checkpoint` 显式入口校验 schema `course81_regression_checkpoint_v1`、variant=`regress`、model_state keys/shape/dtype/有限性、冻结 backbone 与正式模型一致、输出统计常数、初始冻结下肢 SHA/step、24,485/1,154,287 参数、model_state SHA、候选文件 SHA。未传参数仍加载原始 `regress900.pt`，行为不变。
- 新 best 候选 step900 的 model_state 与正式 `regress900.pt` 逐张量相同（`tensor_equal_official=true`），因此 R0/R1 结果相同是严格复现结果，不宣称精度提升。按冻结协议允许复用已封存 R0，同时实际执行了 R1 48 例：每例 Regression 前向调用 1 次，候选身份与 SHA 记录在每例结果中，未复用旧 Regression 输出缓存；CLI 正向运行也与封存 R0 数组逐数组相等。
- R1 开发集 48（`obstacle_v5`，官方 Local/Gate/Decoder，候选 Regression）：strict **47/48**、action 47/48、feet_correct 47/48、hands_both 48/48、seat_ok 48/48、collision_free 48/48、body_clear 48/48；均值 MPJPE22 **11.891260 mm**、MPJPE55 12.070246 mm；腕左/右 11.8011/10.0437 mm、肘左/右 11.2838/19.3821 mm、踝左/右 6.7129/7.1388 mm；视觉重投影 5.5792 px。唯一失败例 index7（`contact_validation_high_left_01_thigh_left`）。
- 区分能力层级：直接 Regression 单模型 step900 在 old_validation 123 上 action_contact_physical 105/123、physical 113/123、joints_mm 16.5990 mm；在 new_validation 48 上 action 45/48、collision 35/48、seat 45/48、strict_joint 13/48、joints_mm 12.6536 mm。Unified v1（模型+Gate+Decoder，未加求解器）在 48 开发例上 strict 35/48、action 45/48、feet 38/48、hands 43/48、seat 46/48、collision 43/48、body_clear 48/48、MPJPE22 11.8822 mm。加入 `obstacle_v5` 后最终 strict 47/48、action 47/48、feet 47/48、hands 48/48、seat 48/48、collision 48/48、body_clear 48/48、MPJPE22 11.8913 mm。接触状态分类（门控 route 对照清单标签）：route 精确 47/48，活动手正确 47/48（rail 16/16、thigh 16/16、hover 15/16，1 例 hover 预测为 rail）。求解器改变姿态率 13/48（`refinement_applied`），chosen 分布 `v1=35, lower+upper_repair=4, lower=4, v1+upper=3, lower+rail_abstention=1, lower+upper=1`；求解前后最大姿态改变均值 0.01614 rad、最大 0.16086 rad，根平移平均改变 0.2326 mm。
- 负控（`short/last.pt` step12，非正式候选，不参与选权）：参数与正式模型有 10 个张量不同；实际加载后 model_state 身份为 `course81_regression_candidate`，Regression 前向调用 1 次，v1 pose/packed 最大差异 0.1004、vertices 最大差异 0.01535 m；CLI 负控同样记录候选身份且输出与正向不同。证明加载路径真实消费候选权重，不是仅记录身份或复用正式输出。
- 另按任务要求补验 Course-8 `formal/last.pt` 的 Local 候选实际消费：step600、SHA `b02bc8f4...`、与正式 local.pt 有 8 张量/范数 1.2786 差异；CLI 实际加载 last.pt 并记录身份，直接 ResidualModel 前向与 predict_rows 输出完全相等，直接证据重算的 v1 pose/packed/translation 与 CLI 结果逐元素相等（max 0），证据哈希与正式 Local 不同且 CLI v1 与 R0 不同（0.02617）。见 `work/local_candidate_consumption.json`。

## 8. 图表、测试与交付

真实数据 CSV：`training_curves.csv`（1200 步原始损失/子损失/梯度）、`checkpoint_comparison.csv`（四检查点资格/rank/手部/身体/关节/文件哈希）、`sampling_comparison.csv`（1200 步独立重建对照）、`runtime_comparison.csv`（历史/课程耗时）。图位于 `plots/`：01 train loss、02 sub-losses、03 gradient norm、04 sampling ratio、05 checkpoint dev scores、06 hand accuracy/body_clear、07 R0/R1 comparison、08 success/failure same-view、09 prediction/pre-IK/refined 同机位三阶段；图和 CSV 的来源/分母/单位/模型/是否精修/成功定义在各图标题与 `plots/plot_metadata.json` 中说明。

测试更新 `tests/test_course81_regression_training.py`，覆盖初始化隔离/参数计数、状态头初始化、冻结不更新、数据隔离/无效数据、采样配对/随机顺序、真实训练开关默认关闭、非有限拒绝、检查点恢复、选权与 NO_ELIGIBLE、候选校验/实际加载、正式权重保护。执行完整单测、`main.py --verify-only`、SPEC 检查与 `git diff --check`；Course-8 已有改动和成果全部保留。本轮未提交、未推送、未合并、未替换任何正式权重，停止在 Course-8.1，未进入 Course-8.2。

## 9. 尚未解决与 Course-8.2 准备

- 新 Regression 最佳模型与正式 regress900 逐张量相同，因此没有精度提升；它是严格训练/复现验证和可追溯候选入口。
- 直接 Regression 单模型仍有 index7 等严格接触/身体几何失败，需后续 Gate/Decoder 或 solver 补充；不影响本次真实训练完成结论。
- `gate_240.pt` 的 Course-8.2 真实训练尚未开始：已有 Gate 训练控制循环和需显式授权的 `--fit`，但尚无本轮对真实历史数据加载、冻结协议、开发/选权与候选推理入口的完整 Course-8.2 实现；因此不宣称可直接进入 Course-8.2。
