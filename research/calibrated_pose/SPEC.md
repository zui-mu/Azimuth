---
id: azimuth/research/calibrated_pose
parent: azimuth/research
status: prototype
owns: [research/calibrated_pose/]
---

# 校准观测研究入口

## 职责（Responsibility）

为「冻结基线 + 共享二维观测校准」研究提供薄入口。检查点 1 已完成几何基线的验证与对照；
检查点 2 在同一观测契约上训练轻量校准模型。本入口不改变正式 `expanded` 发布路径、
不写回封存归档，也不重训任何既有权重。上游归属见 [研究运行时](../SPEC.md)。

## 对外公开入口（Public Surface）

- `python -B -m calibrated_pose.stage0 --case <pose_id> --output <目录> [--skip-fit]`：
  在归档 DWPose 观测上重算 A 三角化与 image-only G1，逐项比对封存输出，并测量原二维项的
  权重语义。结果写入 `results.json` 与 `REPORT.md`。
- `python -B -m calibrated_pose.eval26 --output <目录>`：对登记案例跑 A/B 两臂的三角化、
  无轮廓 G1 与有轮廓 G1，逐例追加 `results.jsonl`。
- `python -B -m calibrated_pose.report --ledger <results.jsonl> --output <目录>`：
  汇总 26 姿成绩单、逐例配对表、已知坏点、三阶段骨盆与预注册判定。
- `python -B -m calibrated_pose.stage3 --output <目录>`：统计局部躯干坐标系与留一视图特征。
- `python -B -m calibrated_pose.audit26 --ledger <results.jsonl> --output <目录>`：只读逐关节平局选择与非平局一致性审计。
- [protocol.json](protocol.json) 为预注册协议，SHA-256 `919ec308…`；运行时记录的哈希必须与之一致。
- `candidate_b.choose` 是三角化平局策略；`ObservationContract` 是三角化与二维拟合共用的唯一观测契约。
- `python -B -m calibrated_pose.cp2_run --output <本轮审计目录> --phase compile|train|score|hip`：
  按检查点 2 预注册协议编译训练与评分数据、做 20 姿谱系分组折外训练、运行四层验收和有条件的髋部权重消融。
- `python -B -m calibrated_pose.cp2_run --output <本轮审计目录> --phase infer --case <id> --weights <pt>`：
  仅从运行时三图观测和 CAD 产生校准观测 NPZ；不读取原姿或评分标签。
- `python -B -m calibrated_pose.cp2_report --output <本轮审计目录>`：生成训练/开发分桶成绩与折内/折外曲线。
- `python -B -m calibrated_pose.cp2_inference_review --output <全新本地审计目录>`：零训练补算
  `Raw_A` 与 `Calib_Offset_Only` 的 G1 髋部系数 1.0，复用封存的 `Calib_Full` 1.0 收据；
  与 0.12 逐姿配对，并输出可靠度分布和 `manual_bench_03` 逐关节归因。
- `python -B -m calibrated_pose.cp2_fidelity_run --output <预注册本地目录> --phase train|score|report`：
  固定 A 的三角化支持对，进行一次 20 姿五折、整身保真选权的短实验；开发六姿仅在选权后评分。
- `python -B -m calibrated_pose.cp2_fidelity_diagnose --output <全新本地目录> --phase points|decompose|reliability|contour|report`：
  只读封存收据，定位 `Rel21` 随 2D 修点恶化的传导层（3D 三角化 / G1 初始化 / G1 2D 目标），
  并解耦固定 A 支持与有界可靠度的 G1 权重；0 训练、不选新权重、不替换 Raw_A。
- `python -B -m calibrated_pose.cp2_fidelity_diagnose --output <全新本地目录> --phase prereg|guard`：
  先写 `protocol_guard.json`（含 SHA-256）再跑 8 臂零训练消融；`B2_fid` 只补 20 训有轮廓。
- `python -B -m calibrated_pose.cp2_fidelity_diagnose --output <全新本地目录> --phase m1-accept`：
  晋升后验收：20 训按 5 折折外权重重算、6 开发走唯一最终权重、`raw_a` 回滚对齐封存位姿。
- `calibrated_pose.m1_runtime`（在线求解）：`solve(contract, masks, cad, body, policy=..., state=...)`；
  `--pose-policy raw_a|m1` 见 `video_guided_pose.geometry.wholebody`。权重 `assets/calibrator_cp2_final.pt`
  SHA-256 `f2faaac3…`，加载前校验，不符即报错。

## 依赖与越界禁令（Allowed Dependencies & Forbidden Reaches）

- 只通过既有公开入口复用 `video_guided_pose.geometry.coarse`、`video_guided_pose.observations`
  与 `azimuth.body`/`azimuth.fit`/`azimuth.geometry`/`azimuth.silhouette`；不复制、不改写这些实现。
- `azimuth.geometry.reconstruct_joint` 只暴露默认关闭的 `pair_policy` 钩子；关闭时必须与历史基线
  逐字节等价（26 姿无轮廓与有轮廓 G1 均为 26/26 逐字节复现）。
- 归档观测与封存 G1 产物以只读方式消费；主仓资产以绝对路径只读引用并记录 SHA-256。
- 输出只写入调用方指定的 `outputs/local_audit/` 目录。

## 数据契约与不变量（Data Contract & Invariants）

- 观测沿用三视角契约：像素 `u` 向右、`v` 向下，单位像素；相机为家具系米制。
- 三角化沿用 A 的参数：最小有效角 `2.5°`、内点重投影窗 `9 px`、权重为原始检测置信度。
- 统一观测契约每个「视图 × 关节」显式携带 `uv_px`、`valid`、`raw_confidence`、`final_reliability`；
  三角化与 G1 二维拟合共同且仅读取 `final_reliability`。可靠度小于等于 0 的槽位按未观测处理。
- 候选 B 仅在至少三个有效观测、最高候选票数恰为 2、且至少两候选同获 2 票时改平局排序；
  3 票共识与非平局点必须与 A 逐点相同。主项为局部雅可比三维不确定度（`sigma3d_mm`，像素噪声 5 px，上限 400 mm），
  次项为被排除视图的最小重投影像素残差（鲁棒上限 150 px），置信度和仅作末位 tie-break；
  少于三个有效视图或少于两个合格候选时回退 A；B 不新增缺测。
- 原二维损失按权重和归一化（`sum(w*penalty)/sum(w)`），髋部系数 `0.12` 只应用一次；
  这两项以单测固定，任何改动都需先证明 A 仍可逐位复现。
- 姿态输出为原生 SMPL-X 轴角弧度与原生轴序米制平移；评分使用毫米与度。
- 整身主分数为家具系骨盆绝对误差与去骨盆相对 21 关节误差：
  `mean(norm((J[1:22]-J[0])-(GT[1:22]-GT[0])))`。绝对 21 与绝对 55 只作辅表。
  封存协议 `919ec308…` 的原文字段与 SHA 保留；按相对 21 的裁决需标为事后口径更正。
- 阶段 3 的 `along/across` 以投影躯干长度归一化；双肩和双髋横向符号不一致时横向无效、纵向可保留。
  标签偏移为参考投影减检测像素，训练与推理共用相同的局部变换。
- 留一视图预测对有效夹角小于 10° 或线性化 3D 不确定度超过 150 mm 时不提供残差标签；
  原始残差仅供诊断，对极距离可独立保留。CAD 深度差 `z_joint-z_cad` 用家具原三角面最近正射线交点，
  正值为粗点在家具后方；点、像素、交点或深度不确定度缺失均记未知。
- 检查点 2 的训练与推理共同使用 `cp2.runtime_features`：输入为冻结 A 原观测、相机、CAD 与仅由它们得到的粗三维点。
  26 维输入包含 12 关节 one-hot、局部躯干坐标与轴掩码、原置信度、可信 LOO、对极距离和 CAD 深度。
  共享网络为 26→32→3（963 参数，GELU、0.25 Dropout），输出局部归一化二维偏移和非负可靠度。
  无法可靠确定纵轴时不动点；横轴左右冲突时横向修正恒为零；检测缺测不被模型补成有效点。
  可靠度由原始置信度乘以 `0.25+1.5*sigmoid(logit)`，有效点限于 `[0.05,1]`。
- 真值投影和真值网格只进入 `cp2.supervised_targets` 与独立评分。20 个训练底姿按 `source_family` 五折隔离；
  早、中、末期模型仅用 20 姿折外二维均值选权。6 个开发姿只作冻结后的回归，不改变训练配置。
  `Simple_Offset` 每折仅统计折内关节局部偏移，最终模型重新用 20 姿训练；Raw A 复用检查点 1 封存结果。
  有轮廓与无轮廓 G1 共用同一次校准后的 `ObservationContract`，候选 B 与正式默认入口保持禁用。

## 关键取舍与已知边界（Decisions & Known Limits）
- 检查点 1 已发现旧 B 越界改动一处 3 票共识。修复后 26 姿观测缺测或 >100 mm 由 64 降至 46，
  但 `manual_table_numbered_04` 的 B 侧 G1 入场失败；在修正的相对 21 主指标和完整 26 姿分母下，
  当前建议保留 A，等待用户最终裁决。旧版“冻结 B”说法不再有效。
- 已知代价：`manual_bench_03` 观测改善后整身仍回退；观测改善不自动传导至骨架。
- 检查点 2 髋部权重专项复核为纯推理：冻结 5 折预测、最终权重、相机、CAD、三角化 A 与轮廓，
  只改变 G1 髋部系数；20 姿训练用折外预测、6 姿开发用封存最终模型，按相同底姿分母统计。
  调权诊断保留原置信度、最终可靠度、逐视图二维误差、支持对与 G1 逐关节误差，相关性不等于因果。
- CP2 保真短实验协议为 `protocol_cp2_fid.json`，SHA-256 `5d05d611…`。模型只输出有界局部
  2D 偏移（上限 0.10 躯干长），学习可靠度不进三角化投票或 G1 权重；零偏移直接复用 A 三维点。
  只用 20 姿谱系折外完成数、骨盆/相对 21 中位与最大逐姿回退选步，6 姿开发不参与选优。
- `prereg2|arbitrate`：先冻结 `protocol_guard2.json` 再跑 M1/M2/B_norm 消融。
- 特征契约：局部躯干坐标系以「髋中点指向肩中点」为纵轴，横轴由纵轴旋转得到；
  新增双肩/双髋符号冲突掩码与局部长度归一化，覆盖率以新审计收据为准。
- 诊断契约：`cp2_fidelity_diagnose` 只读封存收据；固定 A 支持，修正像素只做有界二维偏移；
  G1 分解隔离 2D 目标与 3D 初始化通路；`W0/W150` 只用「零修点或既有修点 + 有界可靠度」，
  禁止可靠度重选支持对；3D 层重算须与 `oof-g1.jsonl` 和 CP1 逐关节一致；真值只进评分。
- 有界改选护栏（`cp2_revote_guard`）：Tier-1 拒绝 Raw_A 无点、重投无点、≥2 臂点缺测（整姿）
  或视差降超 `5°`，被拒关节用修正像素在 A 支持上按原置信度重投；Tier-2 仅 2→2 视、
  跳变 `>200 mm`、可靠度 `<0.5` 时拒绝且只作平行臂；阈值只用 20 训练姿设计。
- mask-IoU 仲裁（`protocol_guard2.json`）：`M1` 池 `{R0, A2-T1}` 仅对轮廓阶段按可见 mask IoU
  （320 px、扣 CAD 遮挡）取 argmax，`|ΔIoU|<1e-6` 或无 mask 回退 `R0`，无轮廓阶段严格取
  `A2-T1`；`B_norm` 单路施加 `w'_vj = r_vj*min(1,2/n_j)`；`M2`（`{R0,A2-parallax}`，
  关 `structural_arm_gap`）仅诊断、不具晋升资格。`M1` 已晋升为研究入口默认轮廓策略
  （0 训练，`raw_a` 为逐位回滚目标；`image_only` 入口固定 `raw_a`，显式 `m1` 直接报错）。
- 晋升门槛：两阶段均 20/20；骨盆与相对 21 中位均改善 ≥5%；逐姿最大回退无轮廓 `≤25 mm`、
  有轮廓 `≤20 mm`；`Abs55` 与坏点不劣于 `R0`；6 开发姿只回归、退化 >5% 仅报告；
  任何护栏/仲裁/选择读取真值即取消资格。
- 当前结果限于标准合成图、指定中性体型与登记机位。
- `b1_physics.refine` 是接在冻结 M1 首摆后的可选入口。联动调整根高与下肢，以地面、原 CAD、可见掩码与抬脚保护约束候选。声明接触和参考姿态只进入独立评分。B1 使用包内的原三角面与包裹检查，收据绑定内核和冻结策略的哈希。原始物理阈值、默认入口和 M1 原档保持冻结。 v2 可按显式协议追加一次受保护的纯垂直根平移，失败时保留 v1 位姿。
- `b2_physics.refine` 通过 `wholebody_eval infer --output-stage baseline --pose-policy m1 --physics-policy b1_b2` 接在 B1 v2 后，独立输出 `b2/` 位姿、网格与收据。缺少手部观测时使用冻结的 10° 上限。只搜索目标碰撞涉事侧的前臂轴旋与腕三轴。固定候选数与单 CPU 线程，维持原 CAD、地面、支撑、抬脚和轮廓护栏。真值与声明接触仅进入独立评分。
