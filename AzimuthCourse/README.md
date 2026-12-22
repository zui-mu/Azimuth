# Azimuth Course

Azimuth —— 基于深度学习与约束搜索的人体家具交互姿态生成系统。

本目录是课程项目的独立运行与训练源码：三张同姿标定 RGB 经 YOLOX、DWPose、多视角三角化与视觉证据融合、Unified v1 自训练模型、Geometry Refiner v2 局部约束搜索与逆运动学，输出 SMPL-X 参数、人体网格、运行记录、同机位对比图与离线 HTML 报告。

## 环境与依赖

- Python 3.12，Azimuth 环境（例如 `E:/Applications/Develop/conda/miniforge/envs/azimuth/python.exe`）
- 依赖见 `requirements.txt`（每行一个可解析依赖）：
  `torch>=2.5`、`numpy>=2.0`、`opencv-contrib-python>=4.10`、`Pillow>=10`
- CPU 推理，进程初始化时设置 torch threads=4、interop threads=1；支持同一进程连续运行多例。
- 本轮未新建全新虚拟环境安装；已完成依赖解析和现有环境版本核验。

## 资产模式

两种模式共用 `configs/assets_manifest.json` 中的逻辑资产 ID、字节数和 SHA-256：

- **开发模式（默认）**：`--asset-mode development` 或默认，读取项目内权威资产路径（`research/unified_v1/assets/`、`model/smplx/`）。通过 `--asset-root` 或 `AZIMUTH_COURSE_ASSET_ROOT` 显式指定根。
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

可选参数：`--asset-root`、`--asset-mode development|standalone`、`--config <runtime.json>`、可重复三次的 `--camera-id`。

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

## 目录

- `main.py`：课程命令行入口
- `src/azimuth/core/`：资产解析/双模式、准备工具辅助、几何与碰撞
- `src/azimuth/prediction/unified/`：独立视觉前端与 Unified v1 推理
- `src/azimuth/solver/refiner/`：Geometry Refiner v2
- `src/azimuth/pipeline.py`、`contracts.py`、`runtime_config.py`、`export.py`、`visualization.py`、`report.py`
- `training/`：四份自训练模型的训练源码、配置解析、数据/损失与零更新 CLI
- `configs/`、`examples/`、`tests/`、`docs/`、`tools/`、`scripts/`

原始研究目录保持只读；原冻结 `research/unified_v1/manifest.json` 未修改。
