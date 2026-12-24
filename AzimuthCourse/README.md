# Azimuth Course

[Course-9 候选、真实三图与 Blender 使用说明](docs/course9_candidates.md)

> [Course-8.2.1 更新授权与候选用途](docs/course821_release.md) 已生效。下文旧训练命令仅保留历史复现信息，实验权重不随 Git 发布。G0/G12 推理须额外指定 --allow-diagnostic-checkpoint。

Azimuth —— 基于深度学习与约束搜索的人体家具交互姿态生成系统。

本目录是课程项目的独立运行与训练源码：三张同姿标定 RGB 经 YOLOX、DWPose、多视角三角化与视觉证据融合、Unified v1 自训练模型、Geometry Refiner v2 局部约束搜索与逆运动学（含 Course-7 障碍感知上肢 IK 与座面/足底联合候选），输出 SMPL-X 参数、人体网格、运行记录、同机位对比图与离线 HTML 报告。

完整工作流、算法、资产、训练入口完成度与已知限制见 [Course-7.1 工作流与边界](docs/course71_workflow.md)，Course-8 Local 真实训练复现见 [Course-8 Local 训练](docs/course8_local_training.md)，Course-8.1 Regression 真实训练与候选接入见 [Course-8.1 Regression 训练](docs/course81_regression_training.md)，Course-8.2 Contact Gate 真实训练、分类贡献分析与候选接入见 [Course-8.2 Gate 训练](docs/course82_gate_training.md)。当前正式默认入口/求解器仍为 `legacy`、正式 `expanded` 与四份正式权重未修改。Course-7.1 最终推荐为 **B30（显式研究 checkpoint）+ `obstacle_v5`（B5）**：开发集严格 47/48 且已曝光历史回归保持 35/36、11/12；原始 A 权重 + `obstacle_v5`（A5）也取得开发集 47/48，但历史回归丢失一个 blind_plain 严格成功，故保留为不依赖研究 checkpoint 的备选，不自动替换正式权重。Course-8 仅授权训练 Local，已完成 12 步短跑、600 步正式训练、历史逐张量等价复现和 L0/L1 开发集评测；新训练 Local 权重通过显式 `--local-checkpoint` 接入，默认仍加载正式 `local.pt`，不自动晋升。Course-8.1 仅训练 Regression=`regress`，已完成 12 步短跑、1200 步正式训练、历史逐张量等价复现、300/600/900/1200 开发 guard/自动选权（选中 step 900）与 R0/R1 48 例开发评测；显式 `--regression-checkpoint` 只消费 Course-8.1 schema 候选，默认仍加载正式 `regress900.pt`。Course-8.2 仅训练 Contact Gate，完成真实 12 步短跑、独立 240 步正式训练与 2 步恢复一致性核对；G240 与历史 `gate_240.pt` 逐张量一致，G0/G12/G240/Gref 在开发集均为活动手 47/48、非活动手误激活 0/48，训练改善概率质量（活动手 NLL 0.0916508→0.0603180，Brier 0.0369788→0.0294358），但开发集 96/96 条记录的可达标签集合为单元素，离散分类与后续求解行为未改变；显式 `--gate-checkpoint` 接入 main/pipeline/UnifiedV1/MirrorGateInference 并严格区分正式历史权重、正式训练候选与诊断候选，默认仍加载正式 `gate_240.pt`。未替换任何正式权重，停止在 Course-8.2。

## 环境与依赖

- Python 3.12，Azimuth 环境
- 依赖见 `requirements.txt`（每行一个可解析依赖）：
  `torch>=2.5`、`numpy>=2.0`、`opencv-contrib-python>=4.10`、`Pillow>=10`
- CPU 推理，进程初始化时设置 torch threads=4、interop threads=1；支持同一进程连续运行多例。
- 本轮未新建全新虚拟环境安装；已完成依赖解析和现有环境版本核验。

## 资产模式

两种模式共用 `configs/assets_manifest.json` 中的逻辑资产 ID、字节数和 SHA-256：

- **开发模式（默认）**：`--asset-mode development` 或默认，读取项目内权威资产路径（`research/unified_v1/assets/`、`model/smplx/` 与课程本地家具网格）；通过 `--asset-root` 或 `AZIMUTH_COURSE_ASSET_ROOT` 显式指定根。课程本地家具 OBJ 使用 `development_base=course`，不依赖历史 `outputs/`。
- **独立课程模式**：`--asset-mode standalone`，只读取课程相对布局：
  `assets/models/{local,regress900,gate_240,decoder_30}.pt`、`assets/detectors/{yolox_l,dw-ll_ucoco_384}.onnx`、`assets/human/SMPLX_NEUTRAL.npz`、`assets/metadata/{config,local_constants,palm_regions}.json`。
  缺失时明确报告缺少的逻辑 ID 与应放位置，**不会静默回退到开发路径**。

准备工具（默认只打印计划；带授权才执行复制）：

```powershell
python -B main.py --asset-plan
python -B tools/prepare_assets.py --plan
python -B tools/prepare_assets.py --source-root <开发资产根> --target-root AzimuthCourse --copy-plan
# 真实复制需单独授权：--execute；本轮未执行独立模式完整模型复制
```

独立模式完整模型运行需在最终交付时准备许可资产后验证；本轮完成布局解析与合成夹具验证。

## 命令

```powershell
# 校验源码、资产、四份自训练权重与模型加载
python -B main.py --verify-only

# 三例固定真实案例（单例）
python -B main.py --case fresh_rest
python -B main.py --case fresh_lap
python -B main.py --case test_high

# 一键完成三例推理、精修、对比图与离线 HTML 报告
python -B main.py --demo-all

# 自定义输入与新输出目录
python -B main.py --views <三视图目录> --furniture <家具描述> --output <新输出目录>
```

可选参数：`--asset-root`、`--asset-mode development|standalone`、`--config <runtime.json>`（支持 `torch_threads`、`torch_interop_threads`、`opencv_threads`，默认 4/1/2）、可重复三次的 `--camera-id`、`--solver-policy legacy|improved|semantic|semantic_ik|improved_v2|improved_v3|stable_v4|joint_v4|seat_v5|obstacle_v5|constrained_v5|seat_recovery_v5`（默认 `legacy` 保持原求解器语义；`improved` 为 Course-5 双区域足底接触/倾角 IK、自适应手部搜索与联合候选排序；`semantic` 分离历史单/双掌区接触语义与几何安全；`semantic_ik` 增加局部大腿表面腕部 IK 与肘部 swivel 联合 IK；`improved_v2` 再增加真实观测证据分阶段共享 48 次精查预算、分层排序和完整回退；`improved_v3` 在 `improved_v2` 基础上采用 Course-6.1 分阶段普通/局部精查预算 5/0、5/2、8/4、16/8，保留局部种子刷新与剩余预算归还普通候选；`stable_v4` 在 `improved_v3` 上增加数值稳定的足底候选分层量化排序（等价长度 0.05 mm、等价角度 0.1°，以稳定候选 ID 打破等价）；`joint_v4` 在 `stable_v4` 上增加最多 3 个下肢候选的上下肢联合 beam 搜索（主候选每手初始 24 次唯一精查、备选各 6 次、剩余预算按潜力再分配，主候选满足运行时保护可提前停止，跨分支共享每手最多 48 次唯一精查）；Course-7 新增 `seat_v5`（`seat_aware_lower=True`，在原 SMALL 保护内增加根高内部/多方向、双向膝提示、踝水平目标与座面联合候选）、`obstacle_v5`（`obstacle_aware_upper=True`，在目标接触保持下根据当前肩肘腕/前臂与局部接触面计算水平避障方向与 swivel 候选，仅在活动手有障碍/碰撞依据时触发）、`constrained_v5`（两者同时开启）以及明确标记的中等幅度诊断策略 `seat_recovery_v5`（`seat_recovery_mode=True`，最大根高 6 mm，仅在普通求解失败且存在足底/座面几何依据时启动，不改变 SMALL/LARGE 定义、不自动成为默认或胜出策略）。）、`--decoder-checkpoint <候选文件>`（Course-6 研究候选，仅接受带完整身份校验的 `course6_decoder_candidate_v1` 文件；默认仍加载原始 `decoder_30.pt`，不修改正式资产清单）、`--local-checkpoint <候选文件>`（Course-8 Local 候选，校验结构/模式/211→43 维度/参数/常数身份与 SHA-256；默认仍加载原始 `local.pt`）、`--regression-checkpoint <候选文件>`（Course-8.1 Regression 候选，校验 schema/variant/192 张量/冻结 backbone/输出统计/初始冻结下肢身份/参数计数与 SHA-256；默认仍加载原始 `regress900.pt`）、`--gate-checkpoint <候选文件>`（Course-8.2 Gate 候选，校验 `course82_gate_checkpoint_v1`、12 参数/5 状态张量、state_order、features、anchors/margins、上游身份、RNG/优化器/protocol/config/model_state SHA、steps 与用途；正式候选要求 240 步、passed 且开发门槛通过，G0/短跑诊断候选仅在显式参数下记录为 diagnostic；默认仍加载原始 `gate_240.pt`）。

Blender 导出（需要本机 Blender，可用 `--blender` 或 `AZIMUTH_BLENDER` 指定）：

```powershell
python -B main.py --case fresh_rest --export-blender
python -B main.py --demo-all --export-blender
python -B main.py --export-result <已有运行目录> --export-blender
```

导出不重新推理，不覆盖已有结果；输出 `blender/interaction.blend`、静态 OBJ、Blender 预览图与回读/编辑验证收据。详情见 `docs/blender.md`。

`--config` 仅支持实际生效字段 `torch_threads` 和 `torch_interop_threads`；未知字段（包括试图修改权重、阈值或算法）会被明确拒绝，不会静默忽略。

## 输出

单例输出目录（独占创建，不覆盖已有结果，不写入封存历史目录或 `outputs/training/`）：

- `result.npz`：11 个数组（faces + v1/refined 各 5 数组）
- `decision.json`、`run.json`、`metrics.json`（兼容原有四文件）
- `prediction_summary.json`：四模型实际调用条件与用途
- `summary.json`、`report.html`、`visualization/`：真实图、检测关键点、v1/精修骨架投影、并排对比、轻量网格投影

`--demo-all` 输出根目录包含 `summary.json`、`report.html` 及每例子目录；某例失败时保留该例失败原因与分母并继续其余案例。

## 训练源码（Course-2 / 2.1）

```powershell
python -B -m training.train_classifier --inspect
python -B -m training.train_classifier --dry-run
python -B -m training.train_classifier --evaluate

python -B -m training.train_local --inspect
python -B -m training.train_local --dry-run
python -B -m training.train_local --evaluate

python -B -m training.train_regression --inspect
python -B -m training.train_regression --dry-run
python -B -m training.train_regression --evaluate

python -B -m training.train_decoder --inspect
python -B -m training.train_decoder --dry-run
python -B -m training.train_decoder --evaluate
```

Contact Gate 已包含完整真实训练、候选 checkpoint 与推理接入代码（配置读取、数据特征重建、AdamW、前向、损失、反向、梯度裁剪、更新调用、开发评价、检查点保存/恢复、候选校验）。`--dry-run` 使用拦截优化器执行 240 步控制流，实际参数更新为 **0**；`--fit` 需要单独授权环境变量 `AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1`，并强制 `--data-json`、`--out-dir`、冻结 `--protocol`；直接调用 `fit_real_training()` / `training_loop(intercept_only=False)` 同样校验授权和输出路径。详情见 `docs/training.md`、`docs/models.md`、`docs/datasets.md`、`docs/course82_gate_training.md`。

Course-8.2 Contact Gate 真实训练与显式候选推理（仅更新 12 个可训练参数；正式 `gate_240.pt` 不覆盖）：

```powershell
# 1) 真实重建 288 条逐手特征（仅 new_train/new_validation；Path A/B 分开报告）
python -B -m training.train_classifier --prepare-data --data-root <项目根> --manifest <unified_contact>/data/manifest.json `
  --evidence-root <unified_contact> --reference-data <historical_gate_training>/data.json `
  --out-dir <新目录>/feature_build
# 2) 在真实 optimizer.step 前冻结协议；G0 为零更新诊断候选
python -B -m training.train_classifier --freeze-protocol --data-json <新目录>/feature_build/gate_data.json `
  --protocol-out <审计目录>/protocol_course82.json --out-dir <审计目录>
python -B -m training.train_classifier --write-g0 --data-json <新目录>/feature_build/gate_data.json `
  --out-dir <审计目录>/review/g0 --protocol <审计目录>/protocol_course82.json
# 3) 真实 12 步短跑、独立正式 240 步、可选 2 步恢复一致性验证
$env:AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING = '1'
python -B -m training.train_classifier --fit --data-json <新目录>/feature_build/gate_data.json `
  --out-dir <审计目录>/short --protocol <审计目录>/protocol_course82.json --steps 12
python -B -m training.train_classifier --fit --data-json <新目录>/feature_build/gate_data.json `
  --out-dir <审计目录>/formal --protocol <审计目录>/protocol_course82.json --steps 240
python -B -m training.train_classifier --fit --resume --checkpoint <审计目录>/short/gate.pt `
  --data-json <新目录>/feature_build/gate_data.json --out-dir <审计目录>/recovery `
  --protocol <审计目录>/protocol_course82.json --steps 14
# 4) 显式消费 Gate 候选（默认仍加载正式 gate_240.pt）
python -B main.py --views <三视图目录> --furniture <家具JSON> --solver-policy obstacle_v5 `
  --gate-checkpoint <审计目录>/formal/gate.pt --output <新输出目录>
```

未设置授权环境变量时 `--fit` 返回 2；`--resume --checkpoint` 用于恢复一致性验证。Course-8.2 实际结果：短跑 12 步与独立正式 240 步真实更新（另有 2 步恢复对照），G240 与历史 `gate_240.pt` 逐张量一致；活动手 47/48（rail 16/16、thigh 16/16、free 15/16）、非活动手 0/48；G0/G12/G240 概率质量分别改善；开发集 96/96 记录可达分类标签固定，训练未改变离散分类标签或 48 例后续求解行为；详见 `docs/course82_gate_training.md` 与审计目录 `outputs/experiments/course82-gate-training-20261223T142219Z/`。默认入口、正式权重与求解器未修改。

Course-8 Local 真实训练入口（仅更新 `ResidualModel(mode="local")`，34,027 参数；正式 `local.pt` 不覆盖）：

```powershell
$env:AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING = '1'
python -B -m training.train_local --fit-constants --train <train_dir> --data-root <项目根> --out-dir <新目录>/constants
python -B -m training.train_local --fit --train <train_dir> --validation <validation_dir> --data-root <项目根> `
  --constants <新目录>/constants/constants.json --out-dir <新目录>/short --steps 12 --validate-every 12
python -B -m training.train_local --fit --train <train_dir> --validation <validation_dir> --data-root <项目根> `
  --constants <新目录>/constants/constants.json --out-dir <新目录>/formal --steps 600 --validate-every 60
python -B main.py --views <三视图目录> --furniture <家具JSON> --solver-policy obstacle_v5 --local-checkpoint <新目录>/formal/best.pt --output <新输出目录>
```

未设置 `AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING=1` 时 `--fit` 明确拒绝；`--resume` 支持恢复模型/优化器/RNG 状态；`best.pt` 只由验证损失决定。Course-8 实际结果：12 步短跑与 600 步正式训练完成，最佳 step 540（验证 0.3502218723），与历史 `formal/local` 的 600 步采样、损失/子损失、梯度、11 个验证点、模型/优化器张量及验证预测逐项精确一致；L0/L1 开发集均为 47/48，详见 `docs/course8_local_training.md`。

Course-8.1 Regression 真实训练入口（仅更新 `TrainableUpperPose` 的 `regressors/states`，24,485 可训练参数；使用冻结下肢 step1200 初始化，禁止用 `regress900.pt` 初始化；正式 `regress900.pt` 不覆盖）：

```powershell
$env:AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING = '1'
python -B -m training.train_regression --fit --data-root <项目根> --manifest <unified_contact>/data/manifest.json `
  --stage1-root <stage1_run> --evidence-root <unified_contact> --initializer <stage1_run_parent>/azimuth-c1-stabilize-20261125T002422-0600/formal/frozen/unified.pt `
  --config configs/training/pose_regression.yaml --out-dir <新目录>/short --steps 12 --threads 4 --protocol <审计目录>/protocol_course81.json
python -B -m training.train_regression --fit --data-root <项目根> --manifest <unified_contact>/data/manifest.json `
  --stage1-root <stage1_run> --evidence-root <unified_contact> --initializer <lower.pt> `
  --out-dir <新目录>/formal --steps 1200 --threads 4 --protocol <审计目录>/protocol_course81.json
python -B main.py --views <三视图目录> --furniture <家具JSON> --solver-policy obstacle_v5 `
  --regression-checkpoint <新目录>/formal/best.pt --output <新输出目录>
```

未设置授权环境变量时 `--fit` 返回 2；`--resume --checkpoint <checkpoint>` 用于恢复一致性验证。`best.pt` 由冻结 guard/lexicographic rank 自动选择（无合格返回 `NO_ELIGIBLE_CHECKPOINT`）；本轮结果：短跑 12 步、正式 1200 步均实际更新，自动选 step 900（rank 29,13,35），与历史 short/formal 日志节点、四份开发报告/guard、采样计数、best/last 模型与优化器逐张量一致；新 best 与正式 `regress900.pt` 逐张量相同，R0/R1 开发集 48 例均为 strict 47/48、MPJPE22 11.8913 mm，详见 `docs/course81_regression_training.md`。

Course-6 真实 Decoder 微调入口（仅更新 `ForwardRailTargets.mapping`，12,391 参数；数据清单/证据来自冻结训练合同；不覆盖原始 `decoder_30.pt`）：

```powershell
python -B -m training.train_decoder --prepare-data --output <项目内数据准备目录> --dataset-cache <项目内缓存文件> --data-root <数据根> --manifest <manifest.json>
python -B -m training.train_decoder --fit --arm B --output <项目内新目录> --dataset-cache <项目内缓存文件> --data-root <数据根> --manifest <manifest.json>
python -B -m training.train_decoder --fit --arm C --output <项目内新目录> --dataset-cache <项目内缓存文件> --data-root <数据根> --manifest <manifest.json>
python -B -m training.train_decoder --fit --arm B --steps 5 --output <项目内短跑目录> --data-root <数据根> --manifest <manifest.json>
python -B main.py --case fresh_rest --solver-policy obstacle_v5 --decoder-checkpoint <候选 candidate_decoder_step_*.pt> --output <新输出目录>
```

训练数据也可通过 `AZIMUTH_COURSE_DATA_ROOT`、`AZIMUTH_COURSE_TRAIN_MANIFEST`、`AZIMUTH_COURSE_TRAIN_EVIDENCE`、`AZIMUTH_COURSE_VALIDATION_EVIDENCE` 显式指定，不再硬编码固定时间戳目录；历史 `course61` 诊断需显式路径或 `AZIMUTH_HISTORY_*` 环境变量。训练入口完成度（Local 已有 Course-8 真实训练；Regression 已有 Course-8.1 真实训练/复现/候选入口；Gate 已有 Course-8.2 真实训练/复现/候选入口；Decoder 有 Course-6 mapping 微调收据）见 `docs/course71_workflow.md` 与 `docs/course82_gate_training.md`。

配置见 `configs/training/pose_regression.yaml`（Course-8.1 真实训练）、`configs/training/contact_gate.yaml`（Course-8.2 Gate 真实训练）与 `configs/training/decoder_finetune_course6.yaml`；冻结的 `target_decoder.yaml` 保持不变。候选文件带 schema、基础权重 SHA-256、数据集缓存 SHA-256、配置 SHA-256、mapping 参数摘要和冻结张量一致性校验。

## 目录

- `main.py`：课程命令行入口
- `src/azimuth/core/`：资产解析/双模式、准备工具辅助、几何与碰撞
- `src/azimuth/prediction/unified/`：独立视觉前端与 Unified v1 推理
- `src/azimuth/solver/refiner/`：Geometry Refiner v2
- `src/azimuth/pipeline.py`、`contracts.py`、`runtime_config.py`、`export.py`、`visualization.py`、`report.py`
- `training/`：四份自训练模型的训练源码、配置解析、数据/损失与零更新 CLI
- `configs/`、`examples/`、`tests/`、`docs/`、`tools/`、`scripts/`
- `docs/course71_workflow.md`：Course-7.1 工作流、模型责任、算法、训练入口完成度与已知限制
- `docs/course8_local_training.md`、`docs/course81_regression_training.md`、`docs/course82_gate_training.md`：Course-8/8.1/8.2 真实训练复现、候选接入与边界

## 评价与交付边界

开发集 47/48（`new_development`）不等于通用泛化；历史 `blind_plain` 35/36 与 `blind_varied` 11/12 是已曝光回归，历史 AI 仅报告可用字段且无三维真值。当前不宣称静力平衡、完整物理承重认证或任意家具/体型/真实场景适用；接触语义、双掌区几何支撑与物理承重分别报告。

原始研究目录保持只读；原冻结 `research/unified_v1/manifest.json` 未修改。

## Decoder 原历史续训

课程训练入口 `python -B -m training.train_decoder --forward-rail PHASE --protocol FILE` 通过独立的 forward_rail 配方复现 SDF 第 150 步之后的 240 步。阶段和授权见 [训练说明](docs/training.md)。课程仍默认 legacy 和正式四权重。历史续训、Course-6 微调、显式候选推理分别管理。

## Course-8.3.1 四模型联合复现

输入为同一动作的三张标定 RGB、对应 cameras.json 与 registration.json、公制家具 JSON（地面、座面、碰撞盒和可选扶手）、中性 SMPL-X。目标是生成可编辑的坐姿交互。姿态与网格写到 result.npz，run.json 记录输入及模型身份，prediction_summary.json 记录实际调用和保留原姿的原因。Blender 导出仍使用上文的 --export-result。

原始四模型省略 --model-bundle，求解策略默认 legacy。复现本次实验需 Python 3.12、课程依赖、许可人体、YOLOX、DWPose、原始权重和四份独立训练产物。按资产说明挂载，另设 AZIMUTH_PROJECT_ROOT 指向本地数据根。以下 PowerShell 从课程目录执行。变量由独立验收记录提供，禁止从待验文件即时生成可信摘要。

```powershell
$env:PYTHONPATH="$PWD/src;$PWD;$env:AZIMUTH_DEPS"
$env:AZIMUTH_MODEL_BUNDLE_SHA256=$trustedBundleDigest
$env:AZIMUTH_DECODER_RECEIPT_SHA256=$trustedDecoderReview
python -B main.py --case fresh_rest --solver-policy obstacle_v5 --model-bundle $bundle --output $freshOutput
python -B -P -m training.evaluation.joint predict $observations $predictions --model-bundle $bundle
python -B -P -m training.evaluation.joint score $predictions $preparedCache $scores
```

联合清单格式见 docs/models.md，训练与评分见 docs/training.md。四个独立 checkpoint 参数仍可用于单项诊断，不与联合清单混用。复现使用原始视觉观测、同一家具与图片及冻结物理规则，48 条开发输入覆盖 36 姿、4 个姿态家族、2 件家具。真实 Gate 直接预测 strict 为 35/48，obstacle_v5 后为 47/48。唯一最终失败为 index7，足部与动作未通过。开发成绩没有新盲测效力。课程 strict 不提供全身接触、静力或自交认证。
