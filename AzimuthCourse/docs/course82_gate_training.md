# Course-8.2 Contact Gate 真实训练、分类贡献分析与推理接入

> [Course-8.2.1 更新授权与候选用途](course821_release.md) 已生效。下文旧训练命令仅保留历史复现信息，实验权重不随 Git 发布。G0/G12 推理须额外指定 --allow-diagnostic-checkpoint。

本阶段只处理 Contact Gate（`DistanceGate`），在课程工作树完成真实训练与候选接入，未修改其他三个模型权重、未启动其他训练、未改求解器算法、未替换正式模型、未提交/推送/合并。审计目录为 `outputs/experiments/course82-gate-training-20261223T142219Z/`。

## 1. 网络、输入、输出与初始化

- 输入：每只手 6 维 float32 向量（顺序固定）：`rail_second_patch_m`、`thigh_second_patch_m`、`valid_patch_fraction`、`multi_view_palm_confidence`、`normal_available`、`canonical_normal_down`。几何来自 `upper.seed_pose`、SMPL-X 顶点/关节、家具扶手/大腿面、冻结 Local 证据；左右手顺序固定 `left,right`，在基于预测骨盆朝向和左右髋的同一右手坐标系中计算。
- 输出：rail/thigh/free 三 logits；`free_logit=0`；active logits 为 `clamp((boundaries - features[:,:2]) / temperature, -4.5, 4.5)`；每只手输出 side/valid/state/probabilities/原始 6D 特征/两个距离锚点/学习边界/温度。标签只进入损失和独立评分，不进入推理特征。
- 可训练参数 12：`confidence.weight [2,4]` 8、`confidence.bias [2]` 2、`scale [2]` 2；冻结 buffer `anchors_m [2]`、`margins_m [2]`。
- 初始化：仅用 `new_train` 活动手（96 条）计算 `positive_max[i]=max(x[active & (y==i),i])`、`negative_min[i]=min(x[active & (y!=i),i])`；anchors 为两者中点、margins 为正差，要求 `margins > 0`；开发集不参与；不读取 `gate_240.pt` 参数，网络参数零初始化。
- 本数据得到 anchors **扶手 23.845 mm / 大腿 59.916 mm**，margins **扶手 12.118 mm / 大腿 54.779 mm**。

## 2. 数据重建（Path A / Path B 分开验收）

- 允许读取仅 `new_train` / `new_validation`（96/48 组三视图）；`new_test`、`blind_plain`、`blind_varied`、`historical_ai`、`old_*` 与封存数据从不打开。`load_new_split` 只加载两个新 split；没有调用会自动打开全四 split 的 Regression `load_datasets()`。
- 训练：96 组 / 192 逐手行 / 72 个唯一数值姿态（24 条同姿不同外观为重复观测，不增加独立姿态数）/ 8 family；活动手 rail/thigh/free 各 32，非活动手 96（free）。开发：48 组 / 96 逐手行 / 36 唯一；4 family；活动每类 16；非活动 48。每 group 恰好 left/right 各一，活动/非活动各一。训练与开发按 family、姿态、图像哈希、pose_anchor、uid 全部零交集。
- **Path A（历史固定特征）**：课程登记 `training/datasets/contact_gate_data.json` 与历史 `gate_training/data.json` 结构化比较：288 行、全部字段、数值、标签、身份与顺序一致，最大绝对误差 **0**。
- **Path B（课程源码真实重建）**：`--prepare-data` 使用缓存 pre-Local 观测经原 Local 得到的冻结 post-Local 视觉证据、真实家具/人体、官方 Regression `upper.seed_pose` 与共享 `GeometryFeatures` 重建 288 行；不使用 `upper.final_pose`、参考姿态/网格、历史 Gate 输出概率。与历史及登记夹具比较：最大绝对误差 **0**、均值 **0**、中位数 **0**、P95 **0**、超容差记录 **0**；固定缓存处于 Local 校准之后、Gate 之前的阶段。
- 两条路径各自报告，均通过且未混为一次成功；`feature_identity.json` / `feature_reconstruction.csv` 保存逐项结果。

## 3. 冻结协议与真实训练

- 协议 `protocol_course82.json`（SHA-256 `a0d660e7ee74ab81d00777805e7ed19a45a882326001eba2a714ea323378a5fc`）在重跑真实 `optimizer.step()` 前冻结，锁定 Git HEAD/源码摘要、数据身份/样本顺序、特征、网络、初始化、seed 91423（增强 seed 91434）、AdamW（lr=0.03、wd=0.03、full batch=192）、损失（label_smoothing=0.04、inactive_weight=0.25）、短跑 12/正式 240、CPU 3 torch threads/interop 1、门槛（rail/thigh/free ≥15/16、非活动误触发 0/48）、历史模型与允许/禁止资产范围。
- 真实训练更新：`optimizer.zero_grad(set_to_none=True)` → 前向（真实增强）→ active CE + 0.25 inactive CE → `loss.backward()` → `clip_grad_norm_(..., 5.0, error_if_nonfinite=True)` → `AdamW.step()`；逐步记录 active/inactive/total loss、梯度范数、参数变化。没有任何 dry-run/日志回放/模拟优化替代真实训练；授权环境变量只在相关训练进程设置，未永久修改系统环境。
- **失败尝试（如实保留）**：第一次短跑在 12 次真实更新完成后，收尾统计 `changed_params` 字典生成处因 `any()` 误用于布尔值抛出 `TypeError: 'bool' object is not iterable`，未保存 checkpoint。失败日志、当时的冻结协议 SHA `164911eb...` 与 `failure.json` 保存在 `attempts/short_failed_before_bookkeeping_fix/`。修复仅将字典值改为布尔值（训练数学、损失、增强、门槛均未改变）；随后重新冻结协议再执行短跑/正式/恢复。该失败尝试执行了 12 次真实更新，计入总实际更新数：**本轮实际 optimizer.step 总数 266（成功协议 12+240+2=254 + 失败尝试 12），超过 254 上限 12 次**，在 `known_issues.md` 与 `training_summary.json` 明确登记。失败尝试的权重没有保存或冒充成功。
- **短跑 12 步**：退出码 0、PID 19344、耗时约 0.014 s；3 个参数张量/12 个可训练标量均变化，冻结 buffer 不变；梯度有限且 >0，重载一致；checkpoint `short/gate.pt` SHA-256 `c96f173e...`，`model_state_sha256` `09906c97...`；首末损失 `0.21605335 → 0.21048936`，梯度范围 `0.00690338–0.01155573`；开发活动手 47/48、非活动 0/48，角色为 `short_diagnostic`（`passed=false, short_passed=true`）。
- **独立正式 240 步**：从同一随机初始化和训练数据独立启动（不加载短跑模型，短跑不计入 240），退出码 0、PID 28060、耗时约 0.251 s；3 个参数张量/12 标量变化，buffer 未变；梯度范围 `4.9386e-05–0.01155573`，首末损失 `0.21605335 → 0.20672214`；checkpoint `formal/gate.pt` SHA-256 `fc698cd2...`，`model_state_sha256` `a21bdfea...`；开发活动手 47/48、非活动 0/48，正式门槛通过；角色 `formal_accepted`，状态 `ACCEPTED`；未做多步选权或晋升。
- **恢复一致性 2 步**：从短跑第 12 步 checkpoint 恢复（`--resume`），执行第 13/14 两步真实更新（PID 30944，耗时约 0.004 s）；step13/14 损失与梯度与正式训练对应步完全一致（step13 `0.21098845`，梯度 `0.00665431`；step14 `0.21136609`，梯度 `0.00645545`），step14 模型张量与优化器状态与正式参考快照最大绝对差 **0**。
- **历史复现**：短跑权重与历史 `short/gate.pt` 逐张量一致（max abs diff 0）；正式权重与历史 `formal/gate.pt` 及正式 `gate_240.pt` 逐张量一致（max abs diff 0）；历史首末损失、梯度范围、anchors/margins、开发混淆矩阵一致；历史 `predictions_dev.json` 96 只手概率/状态比较最大差 0、状态不一致 0。只核对了历史实际保存的字段，没有虚构逐步日志。

## 4. G0 / G12 / G240 / Gref 独立评分与概率质量

四组在完全相同的开发输入和评价函数上评分（G0=训练 anchors + 零参数，G12=短跑第 12 步，G240=本轮正式第 240 步，Gref=历史正式 `gate_240.pt`；未用历史权重冒充 G0/G240）。

| 模型 | 活动正确 | rail/thigh/free 召回 | 非活动误激活 | 活动 NLL | 活动 Brier | 非活动 NLL | 非活动 Brier |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| G0 | 47/48 | 16/16, 16/16, 15/16 | 0/48 | 0.0916508 | 0.0369788 | 0.0219748 | 0.0007086 |
| G12 | 47/48 | 16/16, 16/16, 15/16 | 0/48 | 0.0809796 | 0.0355601 | 0.0219748 | 0.0007086 |
| G240 | 47/48 | 16/16, 16/16, 15/16 | 0/48 | 0.0603180 | 0.0294358 | 0.0219748 | 0.0007086 |
| Gref | 47/48 | 16/16, 16/16, 15/16 | 0/48 | 0.0603180 | 0.0294358 | 0.0219748 | 0.0007086 |

- 分类准确率（活动 97.92%，activity 95/96）未因训练改变；训练实际改善概率预测质量：活动手正确类概率均值 G0 0.9226→G240 0.9516、最大概率均值 0.9268→0.9563、top1-top2 gap 0.8584→0.9163；非活动手概率完全不变。
- G0→G12 有 41 只活动手概率出现 >1e-6 变化（平均绝对变化 0.008079，最大 0.02752），G0→G240 平均 0.019744、最大 0.100213，G12→G240 平均 0.012692、最大 0.099537；但 0 个开发标签变化。无证据表明“损失降低”等同于最终姿态改善。
- 分层：rail/thigh/free 召回与错误均集中在 `contact_validation_high_right_01` 的变外观 hover 例 index40（右 hand rail 误判）；左侧活动 24/24、右侧 23/24；plain 36/36、varied 11/12；同姿 12 组中 11 组外观一致（唯一不一致为 index40 与其 plain 对应 index13）；36 唯一姿态中 35 个全外观活动正确。非活动误激活各分层均为 0。

## 5. 表达能力边界（数学与程序复核）

- 边界补偿 `conditioned = tanh(confidence(features[2:]-0.5)) * margins * 0.04`，每类最大偏移为 margin 的 4%：扶手可调边界 **23.360–24.329 mm**，大腿 **57.725–62.107 mm**。温度 `margins*(0.12+0.28*sigmoid(scale))` 范围扶手 1.454–4.847 mm、大腿 6.573–21.912 mm；`free_logit=0`，active logits 截断 ±4.5。
- 开发 96 条逐手记录：落入扶手可调区间 **0/96**，落入大腿可调区间 **0/96**，同时落入 **0/96**。给定开发特征，解析可达 logit 区间产生单元素可达标签集合的记录为 **96/96**（活动 48、非活动 48）——无论 12 个参数如何变化，当前开发集分类标签均不能改变（rail 样例的 `rail` 特征恒小于边界、`thigh` 恒大于边界；hover 样例相反）。
- 程序核验：对每行计算可达 logit 界限与可达标签集合；额外采样 256 组极端参数模型，观察标签始终为解析可达集合子集，固定标签记录违例 0。结论：模型实际学习的是受限距离补偿、置信度校准与条件温度；在当前数据上并未学习离散边界重排。
- `gate_expression_limits.md`、`decision_boundary_analysis.csv`、`gate_classification_results.csv`、`probability_quality.csv` 保存完整逐行与逐模型结果。

## 6. 错误样例定位

- **index19 `contact_validation_low_left_01_rail_left`**（true rail）：左第二近扶手距离 22.789 mm，三掌区到扶手距离 15.245/22.789/32.059 mm（全部水平投影在扶手范围内，垂直间隙 15.245/22.789/32.059 mm），掌心高度 687.2/694.8/704.1 mm，法向无效，观测置信度 0.6006；G240 p_rail/p_thigh/p_free = 0.5799/0.0046/0.4154，argmax rail（正确）。原始三角化到 Local 修正的掌区位移 11.85–22.63 mm。后侧 `unsupported_rail_indices` 未触发，因为触发要求三个可见有效掌区高度相对扶手均 ≥18 mm，而该例最小间隙 15.245 mm；求解器保持 route [0,2]（v1，无精修，strict true）。同姿态不同外观在开发集没有配对记录。
- **index40 `contact_validation_high_right_01_hover_left__varied`**（true hover）：右第二近扶手距离 22.553 mm，三掌区距离 20.099/22.553/39.615 mm，均全投影在扶手范围内，垂直间隙 20.099/22.553/39.615 mm，掌心高度 742.1/744.6/761.6 mm，法向有效（向下分量 -0.7203），置信度 0.6850；Local 修正 6.48–27.70 mm。G240 p_rail/p_thigh/p_free = 0.6120/0.0043/0.3838，argmax rail（错误）；G0 0.5984/0.0044/0.3971，G12 0.6224/0.0041/0.3734，Gref 与 G240 同。原因是第二近掌区距扶手 22.55 mm 落入训练正/负距离边界附近的模糊区，叠加中等置信度与法向，使 rail 概率略高于 free；同姿态 plain 版本 index13 的右第二近距离差 0.001849 m、法向向下分量差 0.035418、置信度差 0.000635，G240 p_rail/p_free=0.3638/0.6292 判 free（route [2,2]）。原始错误无法由当前受限网络纠正（边界不可移动至 22.55 mm 以外）。
- **index40 几何求解器纠错**：Gate 初始 route [2,0]（右手 rail）。`unsupported_rail_indices` 条件 p_rail≤0.72、p_free≥0.25 成立，且独立可见手掌相对扶手间隙 [22.553, 39.615, 20.099] mm 全部 ≥18 mm、free 几何 raw contact/all_clear 为真，于是 `GeometryRefiner` 生成 `lower+rail_abstention` 并 applied route [2,2]；最终 strict false→true、hands_both false→true、right_hand_pass false→true、MPJPE55 16.416→10.912 mm（MPJPE22 8.633→8.747 mm）、pose 最大变化 0.1609 rad；decoder 2 次调用。E0/E1/E2 的该例最终行为一致；G0/G240 的 p_rail 差约 0.014 未跨过 abstention 阈值。
- **index7 `contact_validation_high_left_01_thigh_left`**（true thigh）：Gate p_thigh=0.9808（正确），route [1,2] 精确；`v1+upper` 精修后 left_hand_pass/hands_both 从 false 变 true，但 `feet_correct=false`、`action=false`、`strict=false` 在 v1 与最终均保持（MPJPE22 15.289→15.362 mm，MPJPE55 20.603→19.753 mm，chosen v1+upper）。失败为下肢/足部问题，与 Gate 分类/路由无直接关系；无同姿重复。

完整逐例三视图原图、DWPose 关键点+Local掌区/原始融合点/扶手投影叠图、家具局部几何、初始/最终姿态 npz、候选/拒绝原因与独立评分见 `review/index19/`、`review/index40/`、`review/index7/`；九张图见 `plots/`。

## 7. 推理候选接入与 E0/E1/E2

- 新增 `--gate-checkpoint` 并贯通 `main.py`、`pipeline.py`（`create_session`/`run_case`/`run_demo`）、`UnifiedV1`、`MirrorGateInference`；无参数默认 `gate_240.pt`。`course82_gate_checkpoint_v1` 包含 schema、model_version、model_state、optimizer_state、steps/seed、RNG/增强 generator state、state_order、features、anchors/margins、parameter_count、data_identity、upstream_identity（Regression/Local/SMPL-X SHA、`upper.seed_pose`、`sagittal_right_hand`）、config/protocol/model_state SHA、validation_metrics、passed/short_passed、candidate_role。推理先校验后前向；`legacy_formal`、正式可验收候选、短跑/零初始化诊断候选严格区分；诊断候选仅显式参数下接受并标记 `is_diagnostic`，正常验收不降级。
- 负控：错误 schema/模型类型、state_order、features、张量 shape、NaN、Inf、非正 margin、缺 buffer、model_state SHA 不一致、上游身份错误、步数与用途冲突（formal 12、short 240、initial 1、formal_not_eligible）、缺 RNG、非法 protocol hash 共 16 项全部在推理前拒绝；G0/G12 `require_accepted=True` 拒绝；历史 legacy short 拒绝正式验收。CLI 对 5 类非法候选均返回非零且未创建输出目录；G0/G240 正控通过 `main.py --gate-checkpoint` 实际加载，记录前向次数 1、`candidate_generated=true`、身份 kind，且 index12 右 prob差 0.10021349、与 E1/E2 对应概率完全一致。
- 端到端：固定原始 Local/Regression/decoder_30/obstacle_v5、同一批 48 例开发输入（仅复用 pre-Local 观测缓存；E1/E2 重新计算 Local、Regression、Gate、Decoder 与求解器，不复用 Gate/Decoder/最终姿态缓存）、同一独立评分器。E0 在严格核验 Course-8.1 R1 封存证据（回归候选与正式 tensor 相同、Local 哈希、obstacle_v5、48 行、Gate 概率与 E1 差 0）后复用；E1/E2 实际运行。结果：E0/E1/E2 均 strict **47/48**、action 47/48、feet_correct 47/48、hands_both 48/48、seat_ok 48/48、collision_free 48/48、body_clear 48/48、MPJPE22 **11.891260 mm**；唯一失败 index7。E0/E1/E2 逐例最终指标与路由/应用 route/chosen/rail_abstention/decoder 调用差异均为 0；E1/E2 每例 Gate 前向各 1 次（各 48 次），但 G0→G240 有 41 只活动手概率改变（最大 0.100213），离散标签变化 0。
- Gate 概率的实际下游路径：`geometry_refiner.unsupported_rail_indices` 读取 `gate_sides` 的 p_rail/p_free 与可见掌区间隙阈值；`upper_refiner._real_contact_evidence` 读取 `gate_probability` 决定阶段预算；`pipeline` 将 `gate_sides` 与候选身份写入 `model_usage`/`search_trace`。当前 48 例中概率变化未改变阈值决策，因此“概率改善”与“最终求解行为变化”被明确区分。

## 8. 耗时（实测，CPU 3/4 线程配置）

- 训练进程：短跑 12 步 0.0139 s（约 1.16 ms/步），正式 240 步 0.2508 s（约 1.05 ms/步），恢复 2 步 0.00425 s；失败短跑循环 12 步在保存前报错（日志保留，不冒充成功）。
- 特征重建（144 组三视图 -> 288 手行，Path B 实测重跑）：约 6.51 s；Gate 4 模型×96 行评分约 7 ms。
- 推理：E0 封存 R1 refiner 均值 788.0 ms（中位 229.9 ms，48 例合计 37.825 s）；E1 实际 48 例：refiner 均值 901.1 ms、Local 证据 28.3 ms、Unified v1 50.2 ms、独立评分 268.6 ms、单例全流程均值 1490.7 ms（合计 71.555 s）；E2：824.9 / 26.8 / 47.6 / 245.8 / 1368.0 ms（合计 65.662 s）。耗时为单机 CPU 实测，受热/负载影响，不作为性能优劣结论。逐项见 `runtime_comparison.csv`。

## 9. 复跑命令与边界

```powershell
# 数据路径 A/B
python -B -m training.train_classifier --prepare-data --data-root <项目根> `
  --manifest <unified_contact>/data/manifest.json --evidence-root <unified_contact> `
  --reference-data <historical_gate_training>/data.json --out-dir <新目录>/feature_build
# 冻结协议、G0、真实训练（仅授权进程）
python -B -m training.train_classifier --freeze-protocol --data-json <新目录>/feature_build/gate_data.json `
  --protocol-out <审计目录>/protocol_course82.json --out-dir <审计目录>
python -B -m training.train_classifier --write-g0 --data-json <新目录>/feature_build/gate_data.json `
  --out-dir <审计目录>/review/g0 --protocol <审计目录>/protocol_course82.json
$env:AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING = '1'
python -B -m training.train_classifier --fit --data-json <新目录>/feature_build/gate_data.json `
  --out-dir <审计目录>/short --protocol <审计目录>/protocol_course82.json --steps 12
python -B -m training.train_classifier --fit --data-json <新目录>/feature_build/gate_data.json `
  --out-dir <审计目录>/formal --protocol <审计目录>/protocol_course82.json --steps 240
python -B -m training.train_classifier --fit --resume --checkpoint <审计目录>/short/gate.pt `
  --data-json <新目录>/feature_build/gate_data.json --out-dir <审计目录>/recovery `
  --protocol <审计目录>/protocol_course82.json --steps 14
# 推理消费候选
python -B main.py --views <三视图目录> --furniture <家具JSON> --solver-policy obstacle_v5 `
  --gate-checkpoint <审计目录>/formal/gate.pt --output <新输出目录>
```

边界：开发集 47/48 不等于通用泛化；本阶段只证明 Gate 在固定训练协议、固定开发集与当前特征上的概率质量改善及受限表达能力，不证明关节点/网格/求解器普遍改善；完整物理认证、静力平衡与盲集测试不在本轮；失败短跑尝试与总实际更新数超限、协议修订历史、陈旧/未验证项均记录在 `known_issues.md` 与 `report.md`。未替换正式模型和默认策略，未提交/推送/合并，停止在 Course-8.2，不自动进入 Course-8.3。
