# Course-8：Local 视觉几何残差修正模型真实训练与复现

> 这里记录原实验，新的真实更新必须遵循 [Course-8.2.1 统一预算](course821_release.md)。


## 1. 选择口径与边界

Course-7.1 开发集严格配对中 A5（原始四份正式权重 + `obstacle_v5`）与 B5（Course-6 B30 研究 checkpoint + `obstacle_v5`）均为开发集 47/48，逐例布尔结果一致，平均 MPJPE22 仅差约 0.000462 mm；但冻结开发选择后的已曝光历史回归显示 A5 `blind_plain` 为 34/36，而 B5 为 35/36（B5 多保留一个严格成功、hands_both 多一个、forearm_torso 少一个）。因此：

- **A5**：原始四份正式权重 + `obstacle_v5`，作为课程可复现对照基线；
- **B5**：B30 研究检查点 + `obstacle_v5`，保留为具有历史回归收益的研究候选；
- 不修改历史证据、不自动替换任何正式权重或默认策略。

本轮 Course-8 仅训练 **Local Correction**（`ResidualModel(mode="local")`）；Regression、Gate、Decoder、YOLOX、DWPose、SMPL-X 模板与几何求解器全部冻结。未提交、未推送、未进入 Course-8.1。

## 2. 数据与特征格式

训练/验证数据来自历史 Stage-1 几何缓存（只读，不复制整目录），通过显式 `--train`、`--validation`、`--data-root` 指定：

- 训练 531 条 / 验证 123 条；JSON 行字段包含 `id/anchor/family/bank/action/appearance/points_m/quality/fused_diagnostics/camera_ids/inputs/seat_z_m/floor_z_m` 及监督字段 `foot_gt_m/hand_gt_m/palm_normal_gt/pelvis_gt_m`。
- `points_m` 为 22×3 家具坐标（m），`quality` 为 22×4（有效性、平均读图分数、视角比例、重投影/门槛），无效点填零但由有效性掩码区分；左右顺序固定为 `POINT_NAMES`（左跟、左前掌、右跟、右前掌、左右踝、膝、髋、肩、肘、腕、食指/小指掌指）。
- 若行内没有 `camera_centers_furniture_m`，训练加载器用行 `inputs` 中 `cameras.json`/`registration.json` 的 SHA-256 和显式 `data_root` 恢复家具系相机中心；不读取任何视频/历史 Python 源码；不把验证数据并入训练。
- 验证集按 family、数值姿态哈希、pose_anchor、RGB 哈希和 anchor 检查与训练集零交集。

211 维输入特征、43 维输出语义、单位、残差上限与网络结构见 `configs/training/local_feature_schema.json` 与 `src/azimuth/prediction/unified/_core/local_calibration.py`：

- 0–65：22×3 观测点相对座面缩放坐标（m×2，无效零填充）；
- 66–153：22×4 质量；
- 154–171：左右足部局部基 2×3×3；
- 172–189：左右掌部局部基 2×3×3；
- 190–193：足/掌可靠性与法向有效标记；
- 194–195：座高与座面离地高度（m）；
- 196–210：5 组（左右足、左右手、髋）×3 相机仰角特征。
- 输出：`foot_m [B,4,3]`（m, cap 0.015）、`hand_m [B,2,4,3]`（m, cap 0.025）、`palm_normal [B,2,3]`（单位法向, cap 0.35）、`pelvis_z_m [B]`（m, cap 0.015）；网络 211→96→96→43（LayerNorm/SiLU），参数 34,027。
- `ResidualModel(mode="local")` 的 baseline 仍使用 `world_constant`（与历史一致），仅学习到的残差绕足/掌局部基旋转；未擅自改成 `local_constant`。

## 3. 训练常数、采样与损失

- `--fit-constants` 仅读取训练集，按历史 Stage-1 公式拟合 `offsets/counts/n_train/pelvis_fit_banks/seed/train_receipts`；骨盆仅用 `bench`/`bed`。不得使用验证集、内部留出或历史回归。
- 采样严格复现：`torch.manual_seed(37)`、`np.random.default_rng(37)`；每步先无放回抽 16 条，再各抽最多 2 个 physical pair 与 hand pair，按原始组顺序追加未见样本，再重建 batch 内配对位置；每步保存 `sample_indices/batch_pairs/batch_palm_pairs`。
- 损失复用 `training/losses/local_correction_loss.py` 的 `supervision`/`difference_loss` 六项（权重 `foot_m=1.0, hand_m=1.0, palm_normal=0.35, pelvis_z_m=0.65, foot_pair_vertical=0.45, hand_pairs=0.25`）；屏蔽缺测、保留有效样本分母，拒绝非有限 loss/梯度/参数/验证。

## 4. 真实训练入口

```powershell
$env:AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING = '1'
python -B -m training.train_local --fit-constants `
  --train <数据根>/outputs/training/agent_runs/<stage1_run>/data/train `
  --data-root <项目根> --out-dir <项目内新目录>/constants
python -B -m training.train_local --fit `
  --train <...>/data/train --validation <...>/data/validation --data-root <项目根> `
  --constants <...>/constants/constants.json --out-dir <项目内新目录>/short --steps 12 --validate-every 12
python -B -m training.train_local --fit `
  --train <...>/data/train --validation <...>/data/validation --data-root <项目根> `
  --constants <...>/constants/constants.json --out-dir <项目内新目录>/formal --steps 600 --validate-every 60
```

`--fit` 必须显式设置授权环境变量；默认未授权返回 2。`--resume` 恢复模型/优化器/NumPy/Torch RNG 状态，恢复实验独立目录、额外步数单独记录，不混入 600 步正式训练。`best.pt` 只在验证损失严格下降时写入（不再预设/硬编码 step 540），`last.pt` 在每次验证节点保存；`progress.jsonl` 记录每步。

## 5. 候选 Local 推理接入

`main.py` / `pipeline.py` 新增 `--local-checkpoint <candidate.pt>`；默认仍加载正式 `local.pt`。加载前校验：

- 模式必须为 `local`、结构必须为 `ResidualModel`、参数 key/shape/dtype/有限性、211/43 维、34,027 参数、残差上限、seed/step/validation_loss；
- 与资产 `local_constants.json` 的常数数值/计数/来源哈希一致；
- 记录候选 schema、路径、文件 SHA-256、mapping/model state SHA、constants SHA、config/feature schema 身份到 `run.json` 与 `prediction_summary.json`；`--decoder-checkpoint` 行为保持不变。

L0（正式 `local.pt`）与 L1（新训练 `best.pt`）采用相同 Regression/Gate/Decoder + `obstacle_v5`，同一 48 条开发输入。可复用 Local 之前的原始视觉观测缓存，但必须重新执行 Local 融合预测及下游全部模型/求解/独立评分；不把正式 Local 输出缓存当作 L1。

## 6. 端到端与复现验证口径

- 真实训练完成：12 步短跑与 600 步正式训练均实际执行 `optimizer.step()`，600 步为独立配置、无超参数搜索。
- 历史数值复现：比较初始化、全 600 步采样索引、总损失/六项子损失/梯度范数、11 个验证点、最佳检查点、最终参数、优化器状态及验证集预测；张量优先逐张量一致；PT 整文件 SHA 因元数据不同不作为判据；若不一致记录首次分歧和原因。
- 端到端仅作 L0/L1 对照与开发集评价，无新留出选权、不自动晋升；历史 `blind_plain`/`blind_varied`/AI 不用于训练、调参或选权。
- 训练与推理不引入历史绝对路径、固定时间戳目录、旧 stage1.py 导入或参考标签；本轮输出全部位于项目内新审计目录。

## 7. 本次真实执行结果（审计目录 `outputs/experiments/course8-local-training-20261223T111846Z/`）

- 协议 `protocol_course8.json`（SHA-256 `dfd49d95ce31debc41d83d15843ed123d04e43ee7b5db50c958e0078efb99b64`）在短跑/正式训练前冻结。
- 数据：训练 531 行 / 验证 123 行；唯一数值姿态 337/79（pose_anchor 343/79）；family 66/15；物理配对 136/32；手配对 89/15；训练/验证 family、pose、RGB、anchor 交集均为空；所有 22 点有效率 100%；训练 palm_normal 仅 1 个缺测（1061/1062），其余监督有效分母满额。
- 常数：仅训练集拟合 `constants/constants.json`，与历史 `formal/constants.json` 逐字段完全相等（SHA-256 `8cbc94afbb88ba20e4ae319cf011917f3a5a9d095f121993d3780c765d4db300`）。
- 12 步短跑：12 次真实 `optimizer.step()`，8 个参数张量变化，参数变化范数 1.1594，检查点/优化器/RNG 状态恢复通过，正式权重不变。
- 600 步正式训练：600 次真实更新，8 个参数张量变化，参数变化范数 10.4288；自动验证损失最小值为 step 540（`0.3502218723297119`），最终 step 600 为 `0.42749813199043274`；11 个验证点见 `validation_curves.csv`。
- 历史逐张量复现：600 步采样索引、总损失/六项子损失/梯度范数、11 个验证点、最佳/最终模型与优化器张量、123 条验证预测与历史精确一致（max abs diff 0）；整文件 SHA 仅因新增 schema/源码/特征/数据/恢复元数据不同，详见 `reproduction_comparison.json`。
- 独立有限恢复：从短跑 step 12 的 `last.pt` 恢复到独立目录 `recovery/` 再训练 2 步（step 13–14，额外 2 次更新、与正式 600 步分开计数），step 13/14 损失、子损失、梯度、采样与配对索引与正式训练精确一致。
- 训练前/后 Local 验证集 123 行均值（有效点分母 foot 492/hand 984/palm 246/pelvis 123）：raw DWPose 足 60.35 mm、手 20.38 mm、掌法向 21.02°、骨盆 16.54 mm；world_constant baseline 12.55 mm、10.09 mm、9.04°、3.52 mm；Local 学习模型 8.60 mm、7.41 mm、7.33°、3.93 mm。详见 `local_before_after_errors.csv` 与 `plots/07_local_before_after_errors.png`。
- L0/L1 48 条开发集（原始 Regression/Gate/Decoder + `obstacle_v5`，Local 前原始观测缓存复用并重新执行 Local 与全部下游）：两者 Local 模型权重逐张量完全一致（model_state SHA `dd74cdb8a7c3d6578ab40dd4b211e35e60e266cc01e1b58b6f6406540b04f6a2`），L0 证据与缓存精确一致，L0/L1 48 例证据哈希/布尔/指标全相等：strict 47/48、action 47/48、feet 47/48、hands_both 48/48、seat 48/48、collision 48/48、body 48/48；均值 MPJPE22 11.8913 mm、腕 L/R 11.8011/10.0437 mm、肘 L/R 11.2838/19.3821 mm、踝 L/R 6.7129/7.1388 mm、视觉重投影 5.5792 px；Local 均值足误差 10.08 mm、手误差 9.07 mm、掌法向 7.53°（cos 误差 0.0211）、骨盆高度 2.52 mm；失败例仅 index7。完整逐例见 `local_l0_l1_case_results.csv`、`local_l0_l1_results.json`。
- 图表与 CSV 位于审计目录 `plots/` 与根目录：`training_curves.csv`、`validation_curves.csv`、`checkpoint_comparison.csv`、`local_before_after_errors.csv`，8 张 PNG 覆盖训练/验证/历史对照/六项子损失/梯度/最佳与最终/修正前后/同机位成功失败图。
- 未解决问题：新训练 Local 与历史正式 Local 权重逐张量相同，因此端到端 L0/L1 等价是真实复现结果，不代表 Local 网络精度提升；index7 严格失败仍存在；本轮未训练 Regression/Gate/Decoder，未替换任何正式权重。
