# Azimuth Course

Azimuth —— 基于深度学习与约束搜索的人体家具交互姿态生成系统。

本目录是课程项目的独立运行与训练源码：三张同姿标定 RGB 经 YOLOX、DWPose、多视角三角化与视觉证据融合、Unified v1 自训练模型、Geometry Refiner v2 局部约束搜索与逆运动学（含 Course-7 障碍感知上肢 IK 与座面/足底联合候选），输出 SMPL-X 参数、人体网格、运行记录、同机位对比图与离线 HTML 报告。

完整工作流、算法、资产、训练入口完成度与已知限制见 [Course-7.1 工作流与边界](docs/course71_workflow.md)。当前正式默认入口/求解器仍为 `legacy`、正式 `expanded` 与四份正式权重未修改。Course-7.1 最终推荐为 **B30（显式研究 checkpoint）+ `obstacle_v5`（B5）**：开发集严格 47/48 且已曝光历史回归保持 35/36、11/12；原始 A 权重 + `obstacle_v5`（A5）也取得开发集 47/48，但历史回归丢失一个 blind_plain 严格成功，故保留为不依赖研究 checkpoint 的备选，不自动替换正式权重。

## 环境与依赖

- Python 3.12，Azimuth 环境（例如 `E:/Applications/Develop/conda/miniforge/envs/azimuth/python.exe`）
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

可选参数：`--asset-root`、`--asset-mode development|standalone`、`--config <runtime.json>`（支持 `torch_threads`、`torch_interop_threads`、`opencv_threads`，默认 4/1/2）、可重复三次的 `--camera-id`、`--solver-policy legacy|improved|semantic|semantic_ik|improved_v2|improved_v3|stable_v4|joint_v4|seat_v5|obstacle_v5|constrained_v5|seat_recovery_v5`（默认 `legacy` 保持原求解器语义；`improved` 为 Course-5 双区域足底接触/倾角 IK、自适应手部搜索与联合候选排序；`semantic` 分离历史单/双掌区接触语义与几何安全；`semantic_ik` 增加局部大腿表面腕部 IK 与肘部 swivel 联合 IK；`improved_v2` 再增加真实观测证据分阶段共享 48 次精查预算、分层排序和完整回退；`improved_v3` 在 `improved_v2` 基础上采用 Course-6.1 分阶段普通/局部精查预算 5/0、5/2、8/4、16/8，保留局部种子刷新与剩余预算归还普通候选；`stable_v4` 在 `improved_v3` 上增加数值稳定的足底候选分层量化排序（等价长度 0.05 mm、等价角度 0.1°，以稳定候选 ID 打破等价）；`joint_v4` 在 `stable_v4` 上增加最多 3 个下肢候选的上下肢联合 beam 搜索（主候选每手初始 24 次唯一精查、备选各 6 次、剩余预算按潜力再分配，主候选满足运行时保护可提前停止，跨分支共享每手最多 48 次唯一精查）；Course-7 新增 `seat_v5`（`seat_aware_lower=True`，在原 SMALL 保护内增加根高内部/多方向、双向膝提示、踝水平目标与座面联合候选）、`obstacle_v5`（`obstacle_aware_upper=True`，在目标接触保持下根据当前肩肘腕/前臂与局部接触面计算水平避障方向与 swivel 候选，仅在活动手有障碍/碰撞依据时触发）、`constrained_v5`（两者同时开启）以及明确标记的中等幅度诊断策略 `seat_recovery_v5`（`seat_recovery_mode=True`，最大根高 6 mm，仅在普通求解失败且存在足底/座面几何依据时启动，不改变 SMALL/LARGE 定义、不自动成为默认或胜出策略）。）、`--decoder-checkpoint <候选文件>`（Course-6 研究候选，仅接受带完整身份校验的 `course6_decoder_candidate_v1` 文件；默认仍加载原始 `decoder_30.pt`，不修改正式资产清单）。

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

Contact Gate 已包含完整训练控制代码（配置读取、数据、网络、AdamW、前向、损失、反向、梯度裁剪、更新调用、开发评价、检查点保存/恢复）。`--dry-run` 使用拦截优化器执行 240 步控制流，实际参数更新为 **0**；`--fit` 需要单独授权环境变量，本轮未执行。其余三模型仍为零更新验证与共享网络/损失提取。详情见 `docs/training.md`、`docs/models.md`、`docs/datasets.md`、`docs/deployment.md`。

Course-6 真实 Decoder 微调入口（仅更新 `ForwardRailTargets.mapping`，12,391 参数；数据清单/证据来自冻结训练合同；不覆盖原始 `decoder_30.pt`）：

```powershell
python -B -m training.train_decoder --prepare-data --output <项目内数据准备目录> --dataset-cache <项目内缓存文件> --data-root <数据根> --manifest <manifest.json>
python -B -m training.train_decoder --fit --arm B --output <项目内新目录> --dataset-cache <项目内缓存文件> --data-root <数据根> --manifest <manifest.json>
python -B -m training.train_decoder --fit --arm C --output <项目内新目录> --dataset-cache <项目内缓存文件> --data-root <数据根> --manifest <manifest.json>
python -B -m training.train_decoder --fit --arm B --steps 5 --output <项目内短跑目录> --data-root <数据根> --manifest <manifest.json>
python -B main.py --case fresh_rest --solver-policy obstacle_v5 --decoder-checkpoint <候选 candidate_decoder_step_*.pt> --output <新输出目录>
```

训练数据也可通过 `AZIMUTH_COURSE_DATA_ROOT`、`AZIMUTH_COURSE_TRAIN_MANIFEST`、`AZIMUTH_COURSE_TRAIN_EVIDENCE`、`AZIMUTH_COURSE_VALIDATION_EVIDENCE` 显式指定，不再硬编码固定时间戳目录；历史 `course61` 诊断需显式路径或 `AZIMUTH_HISTORY_*` 环境变量。训练入口完成度（Local/Regression 仅支持 inspect/dry-run/evaluate；Gate 有需授权的 `--fit`；Decoder 有 Course-6 mapping 微调收据但本轮未训练）见 `docs/course71_workflow.md`。

配置见 `configs/training/decoder_finetune_course6.yaml`；冻结的 `target_decoder.yaml` 保持不变。候选文件带 schema、基础权重 SHA-256、数据集缓存 SHA-256、配置 SHA-256、mapping 参数摘要和冻结张量一致性校验。

## 目录

- `main.py`：课程命令行入口
- `src/azimuth/core/`：资产解析/双模式、准备工具辅助、几何与碰撞
- `src/azimuth/prediction/unified/`：独立视觉前端与 Unified v1 推理
- `src/azimuth/solver/refiner/`：Geometry Refiner v2
- `src/azimuth/pipeline.py`、`contracts.py`、`runtime_config.py`、`export.py`、`visualization.py`、`report.py`
- `training/`：四份自训练模型的训练源码、配置解析、数据/损失与零更新 CLI
- `configs/`、`examples/`、`tests/`、`docs/`、`tools/`、`scripts/`
- `docs/course71_workflow.md`：Course-7.1 工作流、模型责任、算法、训练入口完成度与已知限制

## 评价与交付边界

开发集 47/48（`new_development`）不等于通用泛化；历史 `blind_plain` 35/36 与 `blind_varied` 11/12 是已曝光回归，历史 AI 仅报告可用字段且无三维真值。当前不宣称静力平衡、完整物理承重认证或任意家具/体型/真实场景适用；接触语义、双掌区几何支撑与物理承重分别报告。

原始研究目录保持只读；原冻结 `research/unified_v1/manifest.json` 未修改。
